"""Small CPU training session: MicroDuck learns to stay upright on the spring plate.

  python train.py                 # train (resumes nothing, overwrites duck_balance.zip)
  python train.py --steps 100000  # shorter run
  python train.py --eval          # score the saved policy over 20 episodes
  mjpython train.py --watch       # watch it (Mac needs mjpython)
"""
import argparse
import time

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

import trampoline as t

ROBOT = "microduck_rl/src/mjlab_microduck/robot/microduck/robot_groundcontact.xml"
POLICY = "duck_balance"
SKIP = 10           # 10 x 0.002 s = one action every 0.02 s (50 Hz)
MAX_STEPS = 250     # 5 s episodes
SCALE = 0.3         # action of 1.0 moves a joint 0.3 rad from standing


class DuckBalance(gym.Env):
    def __init__(self):
        self.m = t.make(robot=ROBOT, plate=True)
        self.d = mujoco.MjData(self.m)
        t.stand_duck(self.m, self.d)
        self.q0 = self.d.qpos.copy()
        self.ctrl0 = self.d.ctrl.copy()
        m = self.m
        root = next(j for j in range(m.njnt) if m.jnt_type[j] == 0
                    and m.joint(j).name.startswith("duck_"))
        self.qa, self.va = m.jnt_qposadr[root], m.jnt_dofadr[root]
        self.body = m.jnt_bodyid[root]
        joints = m.actuator_trnid[:, 0]
        self.jq, self.jv = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.spring = m.joint("spring")
        self.action_space = gym.spaces.Box(-1, 1, (m.nu,), np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, self._obs(np.zeros(m.nu)).shape, np.float32)

    def _obs(self, last):
        d = self.d
        R = d.xmat[self.body].reshape(3, 3)
        return np.concatenate([
            d.qpos[self.jq] - self.q0[self.jq], 0.05 * d.qvel[self.jv],
            R[2],                                   # which way is up
            0.25 * d.qvel[self.va+3:self.va+6],     # body rotation rate
            R.T @ d.qvel[self.va:self.va+3],        # body velocity
            d.qpos[self.qa:self.qa+2],              # distance from centre
            [d.qpos[self.spring.qposadr[0]] * 10, d.qvel[self.spring.dofadr[0]]],
            last]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.q0
        self.d.qpos[self.jq] += self.np_random.uniform(-0.03, 0.03, self.m.nu)
        self.d.ctrl[:] = self.ctrl0
        mujoco.mj_forward(self.m, self.d)
        self.n, self.last = 0, np.zeros(self.m.nu)
        return self._obs(self.last), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.d.ctrl[:] = self.ctrl0 + SCALE * action
        mujoco.mj_step(self.m, self.d, SKIP)
        self.n += 1
        up = self.d.xmat[self.body][8]              # 1 = perfectly upright
        xy = self.d.qpos[self.qa:self.qa+2]
        height = self.d.qpos[self.qa+2] - t.HEIGHT
        fell = bool(up < 0.6 or height < 0.04 or np.abs(xy).max() > 0.35)
        reward = (1.0 + max(up, 0) ** 4 - 2.0 * float(xy @ xy)
                  - 0.05 * float(np.mean(action ** 2))
                  - 0.1 * float(np.mean((action - self.last) ** 2)))
        self.last = action.copy()
        return self._obs(action), float(reward), fell, self.n >= MAX_STEPS, {}


def evaluate(model, episodes=20):
    env, lengths = DuckBalance(), []
    for e in range(episodes):
        obs, _ = env.reset(seed=1000 + e)
        done = False
        while not done:
            a = model.predict(obs, deterministic=True)[0] if model else np.zeros(env.m.nu)
            obs, _, fell, cut, _ = env.step(a)
            done = fell or cut
        lengths.append(env.n * 0.02)
    full = sum(x >= MAX_STEPS * 0.02 - 1e-6 for x in lengths)
    return f"average {np.mean(lengths):.2f} s upright, {full}/{episodes} lasted the full 5 s"


def watch(model):
    import mujoco.viewer
    env = DuckBalance()
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.m, env.d) as v:
        while v.is_running():
            start = time.time()
            with v.lock():
                obs, _, fell, cut, _ = env.step(model.predict(obs, deterministic=True)[0])
                if fell or cut:
                    obs, _ = env.reset()
            v.sync()
            time.sleep(max(0, 0.02 - (time.time() - start)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--eval", action="store_true")
    a = p.parse_args()
    if a.watch:
        watch(PPO.load(POLICY, device="cpu"))
    elif a.eval:
        print(evaluate(PPO.load(POLICY, device="cpu")))
    else:
        print("before training (hold still):", evaluate(None))
        envs = make_vec_env(DuckBalance, n_envs=a.envs, seed=0)
        model = PPO("MlpPolicy", envs, n_steps=256, batch_size=512, n_epochs=5,
                    learning_rate=3e-4, gamma=0.99, device="cpu", verbose=1, seed=0,
                    policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.5))
        start = time.time()
        try:
            model.learn(a.steps, log_interval=10)
        except KeyboardInterrupt:
            print("stopped early, saving")
        model.save(POLICY)
        print(f"trained {model.num_timesteps} steps in {(time.time()-start)/60:.1f} min")
        print("after training:", evaluate(model))
