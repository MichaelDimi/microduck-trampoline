"""Fine-tune the trampoline backflip so the head and body never touch (spring plate).

Run from microduck_local:
  uv run python train_clean.py --steps 4000000
Starts from policies/trampoline_backflip_cloth (a trainable copy of Saumya's policy).
Saves runs/clean/best.{zip,pkl} and runs/clean/policy.onnx.
"""
import argparse, shutil, sys, time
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

K, C_DAMP = 280.0, 0.6
SRC = Path("policies/trampoline_backflip_cloth")
OUT = Path("runs/clean")


def base_env(lo, hi, seconds, seed=0):
    env = E.make_env(NS(mat="plate", start="drop", drop_lo=lo, drop_hi=hi,
                        seconds=seconds, dr=False, mat_dr=False), seed)
    j = env.model.joint("spring")
    env.model.jnt_stiffness[j.id] = K
    env.model.dof_damping[j.dofadr[0]] = C_DAMP
    env.model.qpos_spring[j.qposadr[0]] = 0.05 * 9.81 / K
    return env


class Clean(gym.Env):
    def __init__(self, seed):
        self.env = base_env(0.08, 0.11, 5.0, seed)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        m = self.env.model
        heads = set(_head_bodies(self.env))
        self.head_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in heads
                           and (m.geom_contype[g] or m.geom_conaffinity[g])]

    def reset(self, seed=None, options=None):
        self.held, self.paid = 0, False
        return self.env.reset(seed=seed)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        e = self.env
        rot = float(e._bf_rot)
        reward = 0.02 * float(r)
        if 1.0 < rot < 6.1:             # keep a margin under the head mid-flip
            gap = min(mujoco.mj_geomDistance(e.model, e.data, g, e.floor_geom, 0.05, None)
                      for g in self.head_geoms)
            reward -= 0.3 * float(np.clip((0.03 - gap) / 0.03, 0, 1))
        if _head_on_floor(e) or _body_floor_contacts(e) > 0:
            return obs, reward - 4.0, True, False, info     # strict metric failed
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


def score(model, vn, seeds, lo=0.09, hi=0.10):
    env = base_env(lo, hi, 8.0)
    act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
    rows = [E.run_episode(env, act, s, 340) for s in seeds]
    n = len(rows)
    return dict(strict=sum(r["success"] for r in rows) / n, flip=sum(r["flip"] for r in rows) / n,
                held=sum(r["held_2s"] for r in rows) / n,
                head=sum(r["head_s"] > 0 for r in rows) / n, body=sum(r["body_s"] > 0 for r in rows) / n)


class Watch(BaseCallback):
    def __init__(self, warm):
        super().__init__()
        self.warm, self.next, self.best, self.t = warm, 0, -1.0, time.time()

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
            self.next += 200_000
            s = score(self.model, self.training_env, range(2000, 2060))
            mark = ""
            if s["strict"] > self.best:
                self.best, mark = s["strict"], "  <- best"
                self.model.save(OUT / "best.zip")
                self.training_env.save(str(OUT / "best.pkl"))
            print(f"CHECK steps {self.num_timesteps:8d} min {(time.time()-self.t)/60:5.1f} "
                  + " ".join(f"{k} {v:.2f}" for k, v in s.items()) + mark, flush=True)

    def _on_step(self):
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--init", default=None, help="folder with best.zip/best.pkl to continue from")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--std", type=float, default=0.07)
    a = ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / "run.json", OUT / "run.json")
    venv = VecMonitor(SubprocVecEnv([lambda i=i: Clean(i) for i in range(a.envs)], start_method="fork"))
    init = Path(a.init) if a.init else None
    vn = VecNormalize.load(str(init / "best.pkl" if init else SRC / "vecnormalize.pkl"), venv)
    vn.training, vn.norm_reward = False, False
    model = PPO.load(init / "best.zip" if init else SRC / "model.zip", env=vn, device="cpu", n_steps=1024, batch_size=1024,
                     n_epochs=5, gamma=0.995, target_kl=0.01,
                     custom_objects=dict(learning_rate=a.lr, lr_schedule=lambda _: a.lr,
                                         clip_range=lambda _: 0.1))
    with torch.no_grad():
        model.policy.log_std.clamp_(max=float(np.log(a.std)))
    print("START std", float(model.policy.log_std.exp().mean()), flush=True)
    model.learn(a.steps, callback=Watch(150_000))
    best = PPO.load(OUT / "best.zip", device="cpu")
    import pickle
    vnb = pickle.load(open(OUT / "best.pkl", "rb"))
    print("FINAL on 200 unseen trials:", score(best, vnb, range(7000, 7200)), flush=True)
    from microduck_local.export_onnx import export
    export(OUT, OUT / "policy.onnx", model_path=OUT / "best.zip", vn_path=OUT / "best.pkl")
    print("EXPORTED", OUT / "policy.onnx", flush=True)
