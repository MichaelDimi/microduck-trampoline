"""Score (and record) the clean-flip policy with the team's scorer.
  uv run python verify_clean.py            # success rate under several conditions
  uv run --with imageio --with imageio-ffmpeg python verify_clean.py --video
"""
import argparse, sys
from types import SimpleNamespace as NS
import mujoco, numpy as np
sys.path.insert(0, "scripts")
import eval_trampoline as E

POLICY = "policies/trampoline_backflip_clean/policy.onnx"


def make(mat="plate", start="drop", lo=0.09, hi=0.10, K=280.0, C=0.6, dr=False):
    env = E.make_env(NS(mat=mat, start=start, drop_lo=lo, drop_hi=hi, seconds=8.0, dr=dr, mat_dr=False), 0)
    if mat == "plate":
        j = env.model.joint("spring")
        env.model.jnt_stiffness[j.id] = K
        env.model.dof_damping[j.dofadr[0]] = C
        env.model.qpos_spring[j.qposadr[0]] = 0.05 * 9.81 / K
    return env


ap = argparse.ArgumentParser()
ap.add_argument("--video", action="store_true")
ap.add_argument("--episodes", type=int, default=100)
a = ap.parse_args()
act, _ = E._policy(POLICY)
if not a.video:
    cases = {"tuned (drop 9-10 cm)": {}, "drop 8-11 cm": dict(lo=.08, hi=.11), "drop 4-6 cm": dict(lo=.04, hi=.06),
             "drop 14-18 cm": dict(lo=.14, hi=.18), "standing start": dict(start="stand"),
             "old plate K450 C1.0": dict(K=450, C=1.0), "noise + delay + DR": dict(dr=True),
             "cloth drop 9-10 cm": dict(mat="cloth")}
    for name, kw in cases.items():
        env = make(**kw)
        n = 20 if kw.get("mat") == "cloth" else a.episodes
        r = [E.run_episode(env, act, 9000 + s, 340) for s in range(n)]
        c = lambda f: sum(bool(f(x)) for x in r)
        print(f"RES {name:22s} strict {c(lambda x: x['success']):3d}/{n}  flip {c(lambda x: x['flip']):3d}  "
              f"held {c(lambda x: x['held_2s']):3d}  head {c(lambda x: x['head_s'] > 0):3d}  body {c(lambda x: x['body_s'] > 0):3d}", flush=True)
else:
    import imageio.v2 as imageio
    env = make()
    ren = mujoco.Renderer(env.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, 0, 0.38), 1.1, 90, -8
    out = []
    for seed in (9000, 9001, 9002):                 # first three trials, not hand-picked
        print("seed", seed, "success", E.run_episode(env, act, seed, 340)["success"])
        obs, _ = env.reset(seed=seed)
        frames = []
        for _ in range(200):
            obs, *_ = env.step(act(np.asarray(obs, np.float32)))
            ren.update_scene(env.data, cam)
            frames.append(ren.render().copy())
        out += frames
        if seed == 9000:
            out += [f for f in frames[:90] for _ in range(4)]
    imageio.mimsave("clean_policy.mp4", out, fps=50)
