# Copyright 2019 Nathan Jay and Noga Rotman
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED: adapted from src/gym/stable_solve.py of the PCC-RL repository
# (Jay et al., "A Reinforcement Learning Perspective on Internet Congestion
# Control", ICML 2019). Changes: ported from stable-baselines (TensorFlow 1,
# PPO1) to stable-baselines3 (PyTorch, PPO) with the PPO1 hyperparameters
# kept; the environment is the IIoT bandwidth-allocation simulator (network_simulator.py)
# instead of PccNs-v0; argparse replaces common.simple_arg_parse; the TF
# SavedModel export for the PCC kernel module is replaced by saving .zip
# models; added episode-level randomization of burst mode and link capacity,
# optional observation/reward normalization, per-class metric logging, and a
# symmetric [-1, 1] action space mapped to [0, 1] shares.

import argparse
import os

import numpy as np
import gymnasium as gym
import gymnasium.spaces as spaces

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from network_simulator import IIoTBandwidthEnv, _default_total_bandwidth_bps

TOTAL_ROLLOUT = 8192   
BATCH_SIZE = 2048      


class RandomizedIIoTEnv(gym.Wrapper):

    def __init__(self, env, modes, headroom_range, seed=None):
        super().__init__(env)
        base = self.env.unwrapped
        self.modes = list(modes)
        self.headroom_range = headroom_range
        self._rng = np.random.default_rng(seed)
        self._baseline_bps = _default_total_bandwidth_bps(base.classes_cfg, headroom=1.0)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(base.num_classes,), dtype=np.float32)

    def reset(self, **kwargs):
        base = self.env.unwrapped
        base.set_burst_mode(str(self._rng.choice(self.modes)))
        lo, hi = self.headroom_range
        base.total_bandwidth_bps = self._baseline_bps * float(self._rng.uniform(lo, hi))
        return self.env.reset(**kwargs)

    def step(self, action):
        a = (np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) + 1.0) / 2.0
        return self.env.step(a)


class ClassStatsCallback(BaseCallback):

    def __init__(self, names):
        super().__init__()
        self.names = list(names)
        self._reset()

    def _reset(self):
        self.tot = {n: dict(arrived=0, delivered=0, lost=0, late=0) for n in self.names}

    def _on_step(self):
        for info in self.locals["infos"]:
            for m in info.get("classes", []):
                d = self.tot[m["name"]]
                d["arrived"] += m["arrived"]
                d["delivered"] += m["delivered"]
                d["lost"] += m["lost"]
                d["late"] += m["deadline_violations"]
        return True

    def _on_rollout_end(self):
        for n, d in self.tot.items():
            a = max(d["arrived"], 1)
            self.logger.record(f"iiot/{n}_delivered_pct", 100.0 * d["delivered"] / a)
            self.logger.record(f"iiot/{n}_deadline_viol_pct", 100.0 * d["late"] / a)
            self.logger.record(f"iiot/{n}_loss_pct", 100.0 * d["lost"] / a)
        self._reset()


def make_env(rank, seed, modes, headroom_range, episode_steps, log_dir):
    def _init():
        env = IIoTBandwidthEnv(burst_mode=modes[0], max_steps=episode_steps,
                               seed=seed + 2 * rank)
        env = RandomizedIIoTEnv(env, modes, headroom_range,
                                seed=seed + 2 * rank + 1)
        return Monitor(env, os.path.join(log_dir, f"monitor_{rank}"))
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="32,16", help="hidden layer widths for policy and value nets")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--model-dir", default="./ppo_models/model_A")
    p.add_argument("--rounds", type=int, default=6, help="checkpoint after each round (repo: 6)")
    p.add_argument("--steps-per-round", type=int, default=1600 * 410, help="repo: 656000")
    p.add_argument("--train-modes", default="off,moderate,severe",
                   help="burst modes sampled per episode ('stress' is best kept for testing)")
    p.add_argument("--headroom", default="1.2,2.0",
                   help="link capacity range as a multiple of the mean load, e.g. 1.2,2.0")
    p.add_argument("--episode-steps", type=int, default=10_000, help="1 step = 1 ms")
    p.add_argument("--n-envs", type=int, default=1, help=">1 uses parallel processes (1, 2, 4 or 8)")
    p.add_argument("--no-normalize", action="store_true", help="disable VecNormalize")
    p.add_argument("--check-env", action="store_true", help="run SB3's env checker first")
    p.add_argument("--device", default="cpu", help="cpu is usually fastest for a 32-16 MLP")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    arch = [int(w) for w in args.arch.split(",")] if args.arch else []
    modes = [m.strip() for m in args.train_modes.split(",")]
    headroom = tuple(float(x) for x in args.headroom.split(","))
    os.makedirs(args.model_dir, exist_ok=True)
    log_dir = os.path.join(args.model_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    print(f"Architecture: {arch}  gamma={args.gamma}  modes={modes}  headroom={headroom}  "
          f"n_envs={args.n_envs}  normalize={not args.no_normalize}")

    if args.check_env:
        from stable_baselines3.common.env_checker import check_env
        check_env(make_env(0, args.seed, modes, headroom, args.episode_steps, log_dir)(), warn=True)
        print("check_env passed")

    fns = [make_env(i, args.seed, modes, headroom, args.episode_steps, log_dir)
           for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns)
    if not args.no_normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=args.gamma, clip_obs=30.0)

    n_steps_per_env = TOTAL_ROLLOUT // args.n_envs
    if n_steps_per_env < 1 or (n_steps_per_env * args.n_envs) % BATCH_SIZE != 0:
        raise ValueError(
            f"--n-envs {args.n_envs} does not split the {TOTAL_ROLLOUT}-step rollout "
            f"into a multiple of batch_size={BATCH_SIZE}; use 1, 2, 4 or 8.")
    print(f"n_steps (per env)={n_steps_per_env}  total rollout={n_steps_per_env * args.n_envs}")

    model = PPO(
        "MlpPolicy", venv,
        policy_kwargs=dict(net_arch=dict(pi=arch, vf=arch)),
        learning_rate=1e-3,
        n_steps=n_steps_per_env,
        batch_size=BATCH_SIZE,
        n_epochs=4,
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=args.seed,
        device=args.device,
    )

    fmts = ["stdout", "csv"]
    try:
        import tensorboard  
        fmts.append("tensorboard")
    except ImportError:
        print("[info] tensorboard not installed; logging to progress.csv only")
    model.set_logger(configure(log_dir, fmts))

    names = [c.name for c in venv.get_attr("classes_cfg", indices=[0])[0]]
    callback = ClassStatsCallback(names)

    def save(tag):
        model.save(os.path.join(args.model_dir, f"ppo_iiot_{tag}.zip"))
        if not args.no_normalize:
            venv.save(os.path.join(args.model_dir, f"vecnormalize_{tag}.pkl"))

    save("round0")
    for i in range(args.rounds):
        model.learn(total_timesteps=args.steps_per_round, callback=callback,
                    reset_num_timesteps=False)
        save(f"round{i + 1}")
    save("final")
    print(f"Done. Models and logs are in {os.path.abspath(args.model_dir)}")


if __name__ == "__main__":
    main()