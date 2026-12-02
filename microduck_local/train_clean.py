"""Fine-tune the trampoline backflip so the head and body never touch.

Run from microduck_local:
  uv run python train_clean.py --steps 4000000
Supports both the spring plate (with optional K/C/DR ramp) and the deformable
cloth mat (--mat cloth). Saves best.{zip,pkl} and policy.onnx to --out.
"""
import argparse, pickle, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace as NS

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

sys.path.insert(0, "scripts")
import eval_trampoline as E
from microduck_local.behaviors.headstand import (_body_floor_contacts, _head_bodies,
                                                 _head_on_floor)
from microduck_local.behaviors.trampoline import _tb_surface_z
from microduck_local.trampoline_scene import cloth_surface_z

K, C_DAMP = 280.0, 0.6
SRC = Path("policies/trampoline_backflip_cloth")
OUT = Path("runs/clean")


def _sphere_dirs(n: int = 512) -> np.ndarray:
    """Uniform directions on S^2 for extracting mesh extreme points in pure numpy."""
    i = np.arange(n, dtype=np.float64)
    phi = np.arccos(1.0 - 2.0 * (i + 0.5) / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


_DIRS = _sphere_dirs()


def _head_extreme_verts(env) -> tuple[int, list[tuple[int, np.ndarray]]]:
    """Return (head_body_id, [(geom_id, extreme_local_verts), ...]) for jaw_soft geoms."""
    m = env.model
    heads = set(_head_bodies(env))
    head_bid = next(iter(heads))
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in heads
             and (m.geom_contype[g] or m.geom_conaffinity[g])]
    out = []
    for g in geoms:
        mid = int(m.geom_dataid[g])
        if mid >= 0:
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            pts = m.mesh_vert[a:a + n]
            idx = np.unique((_DIRS @ pts.T).argmin(axis=1))
            out.append((g, pts[idx]))
        else:
            r = float(m.geom_rbound[g])
            out.append((g, np.array([[0.0, 0.0, -r], [0.0, 0.0, r]])))
    return head_bid, out


def _head_surface_gap(env, head_bid: int, head_verts: list[tuple[int, np.ndarray]]) -> float:
    """Vertical clearance (m) from the lowest head point to the mat/plate under the head.

    Uses extreme mesh vertices rather than mj_geomDistance because mj_geomDistance
    returns 0.0 on one of jaw_soft's 10k-vert meshes even 22 cm above the plate,
    and on cloth e.floor_geom is the ground 25 cm below the mat.
    """
    d = env.data
    min_z = min(float((hv @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g][2])
                for g, hv in head_verts)
    flex = getattr(env, "surface_flex", -1)
    if flex >= 0:
        surf_z = cloth_surface_z(env.model, d, flex, d.xpos[head_bid][:2])
    else:
        surf_z = float(d.geom_xpos[env.floor_geom][2]) + 0.004
    return min_z - surf_z


def _head_penetrating(env) -> bool:
    """True when a head geom physically touches/penetrates the surface (dist <= 0)."""
    n = int(env.data.ncon)
    if n == 0:
        return False
    con = env.data.contact
    floor = env.floor_geom
    mat = getattr(env, "surface_flex", -1)
    heads = _head_bodies(env)
    bodyid = env.model.geom_bodyid
    for i in range(n):
        if float(con.dist[i]) > 0.0:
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
        if int(bodyid[other]) in heads:
            return True
    return False


def _apply_plate_spring(env, k: float, c: float) -> None:
    j = env.model.joint("spring")
    env.model.jnt_stiffness[j.id] = k
    env.model.dof_damping[j.dofadr[0]] = c
    env.model.qpos_spring[j.qposadr[0]] = 0.05 * 9.81 / k


def base_env(lo, hi, seconds, seed=0, mat="plate", k_lo=K, k_hi=K, c_lo=C_DAMP, c_hi=C_DAMP,
             dr=False, mat_dr=False):
    env = E.make_env(NS(mat=mat, start="drop", drop_lo=lo, drop_hi=hi,
                        seconds=seconds, dr=dr, mat_dr=mat_dr), seed)
    if mat == "plate":
        _apply_plate_spring(env, 0.5 * (k_lo + k_hi), 0.5 * (c_lo + c_hi))
    return env


class Clean(gym.Env):
    def __init__(self, seed, mat="plate", drop_lo=0.08, drop_hi=0.11, k_lo=K, k_hi=K,
                 c_lo=C_DAMP, c_hi=C_DAMP, dr=False, mat_dr=False, body_pen_only=False,
                 no_body_term=False, pump_onnx: str | None = None,
                 head_margin: float = 0.03, head_weight: float = 0.3):
        start_mode = "stand" if pump_onnx else "drop"
        ov = {"MICRODUCK_TRAMP_MAT": mat, "MICRODUCK_SPAWN_FAMILY_PROBS": "0.0,0.0,0.0" if pump_onnx else "0.0,0.0,1.0",
              "MICRODUCK_TB_DROP_LO": str(drop_lo), "MICRODUCK_TB_DROP_HI": str(drop_hi),
              "MICRODUCK_EPISODE_S": "6.0"}
        if pump_onnx:
            ov["MICRODUCK_TB_MIN_BOUNCES"] = "2"
        if mat_dr:
            ov["MICRODUCK_TRAMP_DR"] = "1"
        from microduck_local.behaviors import BehaviorEnv
        self.env = BehaviorEnv(E.BEHAVIOR, seed=seed, spawn_overrides=ov,
                               obs_noise=dr, domain_rand=dr, action_delay=dr, random_yaw=dr)
        if mat == "plate":
            _apply_plate_spring(self.env, 0.5 * (k_lo + k_hi), 0.5 * (c_lo + c_hi))
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.mat = mat
        self.k_lo, self.k_hi = float(k_lo), float(k_hi)
        self.c_lo, self.c_hi = float(c_lo), float(c_hi)
        self.body_pen_only = bool(body_pen_only)
        self.no_body_term = bool(no_body_term)
        self.head_margin = float(head_margin)
        self.head_weight = float(head_weight)
        self.pump_fn = E._policy(pump_onnx)[0] if pump_onnx else None
        self.rng = np.random.default_rng(10_000 + seed)
        self.head_bid, self.head_verts = _head_extreme_verts(self.env)

    def reset(self, seed=None, options=None):
        self.held, self.paid = 0, False
        if self.mat == "plate":
            u = float(self.rng.random()) if self.k_hi > self.k_lo else 0.0
            k = self.k_lo + u * (self.k_hi - self.k_lo)
            c = self.c_lo + u * (self.c_hi - self.c_lo)
            _apply_plate_spring(self.env, k, c)
        obs, info = self.env.reset(seed=seed)
        if self.pump_fn is not None:
            e = self.env
            for step in range(40):
                surf = _tb_surface_z(e)
                fclr = min(float(e.data.geom_xpos[e.foot_geoms["left"]][2]),
                           float(e.data.geom_xpos[e.foot_geoms["right"]][2])) - surf
                if step > 8 and fclr >= 0.07:
                    break
                obs, *_ = e.step(self.pump_fn(np.asarray(obs, np.float32)))
            e._bf_rot = 0.0
            e.body_cmd[0] = 0.0
            e.spawn_overrides["MICRODUCK_TB_MIN_BOUNCES"] = "0"
            obs = e._get_obs()
            e.spawn_overrides["MICRODUCK_TB_MIN_BOUNCES"] = "2"
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        e = self.env
        if self.pump_fn is not None:
            obs[55] = 0.0
        rot = float(e._bf_rot)
        reward = 0.02 * float(r)
        if 1.0 < rot < 6.1:             # keep a margin under the head mid-flip
            gap = _head_surface_gap(e, self.head_bid, self.head_verts)
            reward -= self.head_weight * float(np.clip((self.head_margin - gap) / self.head_margin, 0, 1))
        elif rot >= E.FLIP_DONE and self.pump_fn is not None:
            gap = _head_surface_gap(e, self.head_bid, self.head_verts)
            reward -= 0.5 * float(np.clip((0.08 - gap) / 0.08, 0, 1))
        head_fail = _head_penetrating(e) if self.body_pen_only else _head_on_floor(e)
        if self.no_body_term:
            body_fail = False
        elif self.body_pen_only:
            body_fail = E._body_penetrating(e)
        else:
            body_fail = _body_floor_contacts(e) > 0
        if head_fail or body_fail:
            return obs, reward - 4.0, True, False, info     # strict metric failed
        if self.body_pen_only or self.no_body_term:
            if _head_on_floor(e):
                reward -= 0.15                              # inside 1 cm cloth margin
            nb = _body_floor_contacts(e)
            if nb > 0:
                reward -= 0.08 * min(1.0, nb / 2.0)
        c = e.foot_contact_state
        up = float(e._projected_gravity()[2]) < -0.85
        if rot >= E.FLIP_DONE and up:
            reward += 0.1
            self.held += 1
        else:
            self.held = 0
        if self.held >= 100 and not self.paid and c["left"] and c["right"]:
            reward += 10.0
            self.paid = True
        return obs, reward, term, trunc, info


def score(model, vn, seeds, lo=0.09, hi=0.10, mat="plate", k=K, c=C_DAMP, dr=False,
          mat_dr=False, body_pen_only=False, pump_onnx: str | None = None):
    if pump_onnx is not None:
        from microduck_local.behaviors import BehaviorEnv
        ov = {"MICRODUCK_TRAMP_MAT": mat, "MICRODUCK_SPAWN_FAMILY_PROBS": "0.0,0.0,0.0",
              "MICRODUCK_TB_MIN_BOUNCES": "2", "MICRODUCK_EPISODE_S": "6.0"}
        if mat_dr:
            ov["MICRODUCK_TRAMP_DR"] = "1"
        env = BehaviorEnv(E.BEHAVIOR, seed=0, spawn_overrides=ov,
                          obs_noise=dr, domain_rand=dr, action_delay=dr, random_yaw=dr)
        if mat == "plate":
            _apply_plate_spring(env, k, c)
        pump_fn = E._policy(pump_onnx)[0]
        flip_fn = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
        rows = []
        for s in seeds:
            switched = [False]
            step_i = [0]
            def act_combo(o):
                step_i[0] += 1
                if not switched[0]:
                    surf = _tb_surface_z(env)
                    fclr = min(float(env.data.geom_xpos[env.foot_geoms["left"]][2]),
                               float(env.data.geom_xpos[env.foot_geoms["right"]][2])) - surf
                    if step_i[0] > 8 and fclr >= 0.07:
                        switched[0] = True
                        env._bf_rot = 0.0
                if switched[0]:
                    o2 = o.copy()
                    o2[55] = 0.0
                    return flip_fn(o2)
                return pump_fn(o)
            rows.append(E.run_episode(env, act_combo, s, 340))
    else:
        env = base_env(lo, hi, 8.0, mat=mat, k_lo=k, k_hi=k, c_lo=c, c_hi=c, dr=dr, mat_dr=mat_dr)
        act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
        rows = [E.run_episode(env, act, s, 340) for s in seeds]
    n = len(rows)
    key = "success_pen" if body_pen_only else "success"
    return dict(strict=sum(r[key] for r in rows) / n,
                strict_raw=sum(r["success"] for r in rows) / n,
                flip=sum(r["flip"] for r in rows) / n,
                held=sum(r["held_2s"] for r in rows) / n,
                head=sum(r["head_s"] > 0 for r in rows) / n,
                head_s=sum(r["head_s"] for r in rows) / n,
                body=sum(r["body_s"] > 0 for r in rows) / n)


class Watch(BaseCallback):
    def __init__(self, warm, out_dir: Path, eval_every: int, eval_kw: dict, eval_seeds):
        super().__init__()
        self.warm = warm
        self.out = out_dir
        self.eval_every = eval_every
        self.eval_kw = eval_kw
        self.eval_seeds = eval_seeds
        self.next, self.best, self.t = 0, (-1.0, -1e9), time.time()

    def _actor(self, on):
        p = self.model.policy
        for name, w in p.named_parameters():
            if "policy_net" in name or "action_net" in name or name == "log_std":
                w.requires_grad_(on)

    def _on_training_start(self):
        self._actor(False)              # let the critic learn the new reward first

    def _on_rollout_start(self):
        if self.num_timesteps >= self.warm:
            self._actor(True)
        if self.num_timesteps >= self.next:
            self.next += self.eval_every
            s = score(self.model, self.training_env, self.eval_seeds, **self.eval_kw)
            self.model.save(self.out / "last.zip")
            self.training_env.save(str(self.out / "last.pkl"))
            key = (s["strict"], -s["head_s"])
            mark = ""
            if key > self.best:
                self.best, mark = key, "  <- best"
                self.model.save(self.out / "best.zip")
                self.training_env.save(str(self.out / "best.pkl"))
            print(f"CHECK steps {self.num_timesteps:8d} min {(time.time()-self.t)/60:5.1f} "
                  + " ".join(f"{k} {v:.2f}" for k, v in s.items()) + mark, flush=True)

    def _on_step(self):
        return True


def _resolve_init(init_dir: Path | None) -> tuple[Path, Path]:
    d = init_dir or SRC
    for z, p in (("best.zip", "best.pkl"), ("model.zip", "vecnormalize.pkl")):
        zp, pp = d / z, d / p
        if zp.exists() and pp.exists():
            return zp, pp
    raise FileNotFoundError(f"No best.{{zip,pkl}} or model.zip/vecnormalize.pkl in {d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--init", default=None, help="folder with best.zip/best.pkl or model.zip/vecnormalize.pkl")
    ap.add_argument("--out", default=str(OUT), help="output run folder")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--std", type=float, default=0.07)
    ap.add_argument("--warm", type=int, default=150_000, help="steps to freeze actor while critic adapts")
    ap.add_argument("--eval-every", type=int, default=200_000)
    ap.add_argument("--mat", default="plate", choices=("plate", "cloth"))
    ap.add_argument("--k-lo", type=float, default=K)
    ap.add_argument("--k-hi", type=float, default=K)
    ap.add_argument("--c-lo", type=float, default=C_DAMP)
    ap.add_argument("--c-hi", type=float, default=C_DAMP)
    ap.add_argument("--drop-lo", type=float, default=0.08)
    ap.add_argument("--drop-hi", type=float, default=0.11)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--mat-dr", action="store_true")
    ap.add_argument("--body-pen-only", action="store_true",
                    help="on cloth, terminate only on penetrating contact instead of 1 cm margin brush")
    ap.add_argument("--no-body-term", action="store_true",
                    help="keep body contact as dense penalty only (do not kill episode at drop-in leg brush)")
    ap.add_argument("--pump-onnx", default=None,
                    help="optional pump ONNX to jump from standing before handing off to the flip policy")
    ap.add_argument("--head-margin", type=float, default=0.03)
    ap.add_argument("--head-weight", type=float, default=0.3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    init_dir = Path(a.init) if a.init else None
    src_json = (init_dir / "run.json") if (init_dir and (init_dir / "run.json").exists()) else (SRC / "run.json")
    shutil.copy(src_json, out / "run.json")

    def _make_env(i: int):
        return lambda: Clean(
            i, mat=a.mat, drop_lo=a.drop_lo, drop_hi=a.drop_hi,
            k_lo=a.k_lo, k_hi=a.k_hi, c_lo=a.c_lo, c_hi=a.c_hi,
            dr=a.dr, mat_dr=a.mat_dr, body_pen_only=a.body_pen_only,
            no_body_term=a.no_body_term, pump_onnx=a.pump_onnx,
            head_margin=a.head_margin, head_weight=a.head_weight,
        )

    venv = VecMonitor(SubprocVecEnv([_make_env(i) for i in range(a.envs)], start_method="fork"))
    z_path, p_path = _resolve_init(init_dir)
    vn = VecNormalize.load(str(p_path), venv)
    vn.training, vn.norm_reward = False, False
    model = PPO.load(z_path, env=vn, device="cpu", n_steps=1024, batch_size=1024,
                     n_epochs=5, gamma=0.995, target_kl=0.01,
                     custom_objects=dict(learning_rate=a.lr, lr_schedule=lambda _: a.lr,
                                         clip_range=lambda _: 0.1))
    with torch.no_grad():
        model.policy.log_std.clamp_(max=float(np.log(a.std)))
    print(f"START mat={a.mat} k={a.k_lo}..{a.k_hi} drop={a.drop_lo}..{a.drop_hi} "
          f"dr={a.dr} mat_dr={a.mat_dr} body_pen_only={a.body_pen_only} "
          f"init={z_path} std={float(model.policy.log_std.exp().mean()):.4f}", flush=True)

    eval_kw = dict(lo=0.5 * (a.drop_lo + a.drop_hi) - 0.005 if a.drop_hi - a.drop_lo < 0.04 else a.drop_lo,
                   hi=0.5 * (a.drop_lo + a.drop_hi) + 0.005 if a.drop_hi - a.drop_lo < 0.04 else a.drop_hi,
                   mat=a.mat, k=0.5 * (a.k_lo + a.k_hi), c=0.5 * (a.c_lo + a.c_hi),
                   dr=a.dr, mat_dr=a.mat_dr, body_pen_only=a.body_pen_only,
                   pump_onnx=a.pump_onnx)
    eval_seeds = range(2000, 2020 if a.mat == "cloth" else 2060)
    model.learn(a.steps, callback=Watch(a.warm, out, a.eval_every, eval_kw, eval_seeds))
    best = PPO.load(out / "best.zip", device="cpu")
    vnb = pickle.load(open(out / "best.pkl", "rb"))
    final_seeds = range(7000, 7040 if a.mat == "cloth" else 7200)
    print("FINAL on unseen trials:", score(best, vnb, final_seeds, **eval_kw), flush=True)
    from microduck_local.export_onnx import export
    export(out, out / "policy.onnx", model_path=out / "best.zip", vn_path=out / "best.pkl")
    print("EXPORTED", out / "policy.onnx", flush=True)
