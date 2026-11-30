"""Score a trampoline_backflip policy against the PROPOSAL's metric, on either mat.

The one scorer every trampoline number comes from. A trial succeeds when:

  - the duck completes a backflip: integrated backward pitch >= --flip-deg
    (default 340; Saumya's README counted 298, so both are reported);
  - its head and body never touch the mat or the floor during the episode
    (head: jaw_soft; body: everything but head and feet — the env's own
    contact readers, which see the cloth as well as the plate);
  - it lands on both feet and stays upright for 2 s after that landing;
  - each foot moves less than 0.5 m over those 2 s.

Elevated starts (`--start drop`, dropped 8-18 cm onto the mat by default) and
self-lift starts (`--start stand`) are reported as separate rows, as the
proposal asks. The zero-action floor (`--policy zero`) prices doing nothing.

  uv run python scripts/eval_trampoline.py --policy policies/trampoline_backflip/policy.onnx \\
      --mat plate --start stand --episodes 20
  uv run python scripts/eval_trampoline.py --policy policies/trampoline_backflip/policy.onnx \\
      --mat cloth --start drop --drop-lo 0.08 --drop-hi 0.18 --episodes 20 --out /tmp/cloth-drop.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microduck_local import contract as C  # noqa: E402
from microduck_local.behaviors import BehaviorEnv  # noqa: E402
from microduck_local.behaviors.headstand import (  # noqa: E402
    _body_floor_contacts, _head_on_floor)

BEHAVIOR = "trampoline_backflip"
FLIP_DONE = 5.2          # the behavior's own latch (_BF_DONE)
HOLD_S = 2.0
MAX_FOOT_SHIFT_M = 0.5
UPRIGHT_GZ = -0.85       # projected gravity z, which is -1 standing (the env's fall test is gz > thr)


def _body_penetrating(env) -> bool:
    """Body (non-head, non-foot) contact with the mat or floor at NEGATIVE
    distance only. The cloth's 1 cm contact margin lists shins and trunk
    base as 'in contact' while they hover inside the band, where the mat
    pushes weakly; this reading asks whether anything actually penetrates."""
    from microduck_local.behaviors.headstand import _feet_body_ids, _head_bodies
    n = int(env.data.ncon)
    if not n:
        return False
    con = env.data.contact
    heads, feet = _head_bodies(env), _feet_body_ids(env)
    floor, mat = env.floor_geom, getattr(env, "surface_flex", -1)
    bodyid = env.model.geom_bodyid
    for i in range(n):
        if float(con.dist[i]) >= 0.0:
            continue
        a, b = int(con.geom1[i]), int(con.geom2[i])
        fl = con.flex[i]
        if a == floor:
            other = b
        elif b == floor:
            other = a
        elif mat >= 0 and a < 0 and int(fl[0]) == mat:
            other = b
        elif mat >= 0 and b < 0 and int(fl[1]) == mat:
            other = a
        else:
            continue
        bid = int(bodyid[other])
        if bid not in heads and bid not in feet:
            return True
    return False


def _policy(path: str):
    if path == "zero":
        return lambda obs: np.zeros(14, np.float32), "zero action"
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    return (lambda obs: sess.run(None, {inp: obs[None].astype(np.float32)})[0][0].astype(np.float32),
            Path(path).name)


def make_env(args, seed: int) -> BehaviorEnv:
    probs = {"drop": "0.0,0.0,1.0", "stand": "0.0,0.0,0.0"}[args.start]
    ov = {"MICRODUCK_TRAMP_MAT": args.mat,
          "MICRODUCK_SPAWN_FAMILY_PROBS": probs,
          "MICRODUCK_TB_DROP_LO": str(args.drop_lo),
          "MICRODUCK_TB_DROP_HI": str(args.drop_hi),
          "MICRODUCK_EPISODE_S": str(args.seconds)}
    if args.mat_dr:
        ov["MICRODUCK_TRAMP_DR"] = "1"
    return BehaviorEnv(BEHAVIOR, seed=seed, spawn_overrides=ov,
                       obs_noise=args.dr, domain_rand=args.dr,
                       action_delay=args.dr, random_yaw=args.dr)


def run_episode(env: BehaviorEnv, act_fn, seed: int, flip_deg: float, handoff_fn=None) -> dict:
    """One trial. The landing is the FIRST both-feet moment after the flip
    from which the duck stays upright for 2 s: a drop-in flip on the plate
    bounces two or three times and nearly topples at 1.6-1.9 s before it
    settles at 2.3 s (traced 2026-11-29), and counting the first touch as the
    landing scored Saumya's 10/10 drop-ins as 0/10. The settle time (flip
    done -> that landing) is reported so a long bouncy settle stays visible,
    and any body contact in the bounce still fails the strict metric."""
    obs, _ = env.reset(seed=seed)
    max_rot = 0.0
    head_s = body_s = 0.0
    t_done = None
    warnings = 0
    both, upright, feet_xy = [], [], []
    steps = 0
    handed = None
    body_pen_s = 0.0
    for _ in range(env.max_steps):
        o = np.asarray(obs, np.float32)
        if handoff_fn is not None and handed is None:
            c0 = env.foot_contact_state
            if float(env._bf_rot) >= FLIP_DONE and c0["left"] and c0["right"]:
                handed = steps * C.CTRL_DT
        if handed is not None:
            o2 = o.copy()
            o2[55:61] = 0.0        # the flip's phase slots mean nothing to a stand policy
            obs, _, term, trunc, _ = env.step(handoff_fn(o2))
        else:
            obs, _, term, trunc, _ = env.step(act_fn(o))
        steps += 1
        if _body_penetrating(env):
            body_pen_s += C.CTRL_DT
        t = steps * C.CTRL_DT
        if any(w.number for w in env.data.warning):
            warnings += 1
        rot = float(env._bf_rot)
        max_rot = max(max_rot, rot)
        if _head_on_floor(env):
            head_s += C.CTRL_DT
        if _body_floor_contacts(env) > 0:
            body_s += C.CTRL_DT
        if t_done is None and rot >= FLIP_DONE:
            t_done = t
        c = env.foot_contact_state
        both.append(bool(c["left"] and c["right"]))
        upright.append(float(env._projected_gravity()[2]) < UPRIGHT_GZ)
        feet_xy.append(np.array([env.data.geom_xpos[env.foot_geoms[s]][:2] for s in ("left", "right")]))
        if term or trunc:
            break
    hold_n = int(round(HOLD_S / C.CTRL_DT))
    landed_i = None
    foot_shift = 0.0
    if t_done is not None:
        i_done = int(round(t_done / C.CTRL_DT)) - 1
        up = np.asarray(upright)
        for i in range(i_done, steps - hold_n):
            if both[i] and up[i:i + hold_n + 1].all():
                landed_i = i
                win = np.stack(feet_xy[i:i + hold_n + 1])          # (n, 2 feet, xy)
                foot_shift = float(np.linalg.norm(win - win[0], axis=2).max())
                break
    deg = float(np.degrees(max_rot))
    out = dict(
        seed=seed, spawn=env.last_spawn, flip_deg=round(deg, 1),
        flip298=deg >= 298.0, flip=deg >= flip_deg,
        head_s=round(head_s, 2), body_s=round(body_s, 2), body_pen_s=round(body_pen_s, 2),
        handed_t=None if handed is None else round(handed, 2),
        flip_done_t=None if t_done is None else round(t_done, 2),
        landed_t=None if landed_i is None else round((landed_i + 1) * C.CTRL_DT, 2),
        settle_s=None if landed_i is None else round((landed_i + 1) * C.CTRL_DT - t_done, 2),
        held_2s=landed_i is not None,
        foot_shift_m=round(foot_shift, 3), steps=steps, warnings=warnings,
    )
    out["success"] = bool(out["flip"] and head_s == 0.0 and body_s == 0.0 and out["held_2s"]
                          and foot_shift < MAX_FOOT_SHIFT_M)
    # The same trial counting body contact only where something PENETRATES the mat.
    out["success_pen"] = bool(out["flip"] and head_s == 0.0 and body_pen_s == 0.0 and out["held_2s"]
                              and foot_shift < MAX_FOOT_SHIFT_M)
    # The same trial under Saumya's looser reading, for comparison with his README.
    out["landed_upright_298"] = bool(out["flip298"] and out["held_2s"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="ONNX path, or 'zero' for the do-nothing floor")
    ap.add_argument("--mat", default="cloth", choices=("plate", "cloth"))
    ap.add_argument("--start", default="drop", choices=("drop", "stand"),
                    help="drop = elevated start (the bounce spawn); stand = self-lift from the STAND pose")
    ap.add_argument("--drop-lo", type=float, default=0.08)
    ap.add_argument("--drop-hi", type=float, default=0.18)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--flip-deg", type=float, default=340.0)
    ap.add_argument("--dr", action="store_true", help="obs noise + domain rand + action delay + random yaw")
    ap.add_argument("--mat-dr", action="store_true", help="per-episode mat compliance randomization")
    ap.add_argument("--handoff", default=None,
                    help="a second ONNX (e.g. the shipped alpha_stand) that takes over once the flip "
                         "is done and both feet are down; its phase slots are zeroed")
    ap.add_argument("--out", default=None, help="write per-episode JSON here")
    args = ap.parse_args()

    act_fn, label = _policy(args.policy)
    handoff_fn = None
    if args.handoff:
        handoff_fn, hl = _policy(args.handoff)
        label += f" -> {hl}"
    env = make_env(args, args.seed)
    rows = []
    t0 = time.time()
    for k in range(args.episodes):
        r = run_episode(env, act_fn, args.seed + k, args.flip_deg, handoff_fn)
        rows.append(r)
        print(f"  ep {k:3d} {r['spawn']:>14s}  flip {r['flip_deg']:6.1f}°  head {r['head_s']:.2f}s "
              f"body {r['body_s']:.2f}s (pen {r['body_pen_s']:.2f}s)  landed {r['landed_t']} (settle {r['settle_s']})  held2s {int(r['held_2s'])}  "
              f"shift {r['foot_shift_m']:.3f}  {'OK' if r['success'] else '--'}"
              + (f"  WARN {r['warnings']}" if r['warnings'] else ""), flush=True)
    n = len(rows)
    succ = sum(r["success"] for r in rows)
    print()
    print(f"{label} | mat={args.mat} start={args.start}"
          + (f" drop={args.drop_lo}-{args.drop_hi} m" if args.start == "drop" else "")
          + f" | dr={'on' if args.dr else 'off'} mat_dr={'on' if args.mat_dr else 'off'} | {n} episodes, "
          f"{time.time() - t0:.0f} s")
    print(f"  SUCCESS (proposal metric, flip >= {args.flip_deg:.0f}°, no head/body contact, "
          f"upright 2 s, feet < 0.5 m): {succ}/{n} = {100 * succ / n:.0f}%")
    print(f"  flip >= {args.flip_deg:.0f}°: {sum(r['flip'] for r in rows)}/{n}    flip >= 298°: "
          f"{sum(r['flip298'] for r in rows)}/{n}    landed+held (298° reading): "
          f"{sum(r['landed_upright_298'] for r in rows)}/{n}")
    print(f"  head contact: {sum(r['head_s'] > 0 for r in rows)}/{n} episodes, mean "
          f"{np.mean([r['head_s'] for r in rows]):.2f} s    body contact: "
          f"{sum(r['body_s'] > 0 for r in rows)}/{n} episodes (penetrating: "
          f"{sum(r['body_pen_s'] > 0 for r in rows)}/{n})    "
          f"sim warnings: {sum(r['warnings'] for r in rows)}")
    print(f"  SUCCESS with body contact counted only where it penetrates the mat: "
          f"{sum(r['success_pen'] for r in rows)}/{n}    "
          f"flip + held + no head contact (ignoring body): {sum(r['flip'] and r['held_2s'] and r['head_s'] == 0 for r in rows)}/{n}")
    if args.out:
        Path(args.out).write_text(json.dumps({"args": vars(args), "label": label, "rows": rows,
                                              "success": succ, "n": n}, indent=1))
        print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
