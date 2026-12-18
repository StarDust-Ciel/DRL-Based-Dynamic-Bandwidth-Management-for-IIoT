
import argparse
import os
import pickle
from collections import namedtuple
from pathlib import Path

import numpy as np

from stable_baselines3 import PPO

from network_simulator import (
    IIoTBandwidthEnv,
    FixedPriorityAllocator,
    _default_total_bandwidth_bps,
    DEFAULT_TRAFFIC_CLASSES,
)

_ObsStats = namedtuple("_ObsStats", "mean var clip eps")


# policies 

class _StaticPolicy:
    def __init__(self):
        self.fn = FixedPriorityAllocator()

    def __call__(self, obs):
        return self.fn(obs)


class _RandomPolicy:

    def __init__(self, n_classes, seed):
        self.n = n_classes
        self.rng = np.random.default_rng(10_000 + seed)

    def __call__(self, obs):
        return self.rng.uniform(0, 1, self.n).astype(np.float32)


class _PPOPolicy:

    def __init__(self, model, stats, legacy_action=False):
        self.model = model
        self.stats = stats
        self.legacy_action = legacy_action

    def __call__(self, obs):
        if self.stats is not None:
            s = self.stats
            obs = np.clip((obs - s.mean) / np.sqrt(s.var + s.eps), -s.clip, s.clip)
        action, _ = self.model.predict(np.asarray(obs, dtype=np.float32),
                                       deterministic=True)
        if self.legacy_action:
            return action
        return ((np.clip(action, -1.0, 1.0) + 1.0) / 2.0).astype(np.float32)


# loading 
def _load_vecnormalize_stats(path):
    
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        vn = pickle.load(f)
    if isinstance(vn, dict): 
        rms, clip, eps = vn["obs_rms"], vn["clip_obs"], vn.get("epsilon", 1e-8)
    else:
        rms, clip, eps = vn.obs_rms, vn.clip_obs, vn.epsilon
    return _ObsStats(np.array(rms.mean), np.array(rms.var), float(clip), float(eps))


_PPO_CACHE = {}


def _load_policy(tag, model_dir, n_classes, seed, legacy_action):
    if tag == "static":
        return _StaticPolicy()
    if tag == "random":
        return _RandomPolicy(n_classes, seed)

    if tag not in _PPO_CACHE:
        zip_path = os.path.join(model_dir, f"ppo_iiot_{tag}.zip")
        norm_path = os.path.join(model_dir, f"vecnormalize_{tag}.pkl")
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"Missing checkpoint: {zip_path}")
        stats = _load_vecnormalize_stats(norm_path)
        if stats is None:
            print(f"  [warn] no VecNormalize file for '{tag}'; evaluating on raw "
                  f"observations. Only correct if you trained with --no-normalize.")
        _PPO_CACHE[tag] = (PPO.load(zip_path, device="cpu"), stats)
    model, stats = _PPO_CACHE[tag]
    return _PPOPolicy(model, stats, legacy_action)


# env construction 

def _make_env(mode, headroom, episode_steps, seed):
    cap = _default_total_bandwidth_bps(DEFAULT_TRAFFIC_CLASSES, headroom=headroom)
    return IIoTBandwidthEnv(
        burst_mode=mode, total_bandwidth_bps=cap,
        max_steps=episode_steps, seed=seed,
    )


# rollout 
def run_episode(env, policy_fn):
    obs, _ = env.reset()
    T = env.max_steps
    C = env.num_classes
    out = dict(
        sim_time=np.zeros(T, np.float32),
        reward=np.zeros(T, np.float32),
        action=np.zeros((T, C), np.float32),
        shares=np.zeros((T, C), np.float32),
        delivered=np.zeros((T, C), np.int32),
        arrived=np.zeros((T, C), np.int32),
        lost=np.zeros((T, C), np.int32),
        late=np.zeros((T, C), np.int32),
        queue=np.zeros((T, C), np.int32),
        avg_latency_ms=np.zeros((T, C), np.float32),
    )
    for t in range(T):
        action = policy_fn(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        out["sim_time"][t] = info["sim_time"]
        out["reward"][t] = reward
        out["action"][t] = action
        out["shares"][t] = info["allocation_shares"]
        for ci, m in enumerate(info["classes"]):
            out["arrived"][t, ci] = m["arrived"]
            out["delivered"][t, ci] = m["delivered"]
            out["lost"][t, ci] = m["lost"]
            out["late"][t, ci] = m["deadline_violations"]
            out["queue"][t, ci] = m["queue_len"]
            out["avg_latency_ms"][t, ci] = m["avg_latency_ms"]
        if terminated or truncated:
            break
    out["class_names"] = np.array([c.name for c in env.classes_cfg])
    return out


# main 

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="./ppo_models/model_A")
    p.add_argument("--checkpoints", default="final,static,random",
                   help="Comma-separated tags: PPO checkpoint tags (filename "
                        "ppo_iiot_{tag}.zip), plus the special tokens "
                        "'static' and 'random'")
    p.add_argument("--modes", default="off,moderate,severe,stress")
    p.add_argument("--headrooms", default="1.2,1.5,2.0",
                   help="headroom multipliers over mean load")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--episode-steps", type=int, default=10_000)
    p.add_argument("--out", default="./results")
    p.add_argument("--overwrite", action="store_true",
                   help="re-run and replace existing .npz files")
    p.add_argument("--legacy-action", action="store_true",
                   help="checkpoints from the old train_ppo.py (no (a+1)/2 mapping)")
    args = p.parse_args()

    checkpoints = [s.strip() for s in args.checkpoints.split(",") if s.strip()]
    modes = [s.strip() for s in args.modes.split(",") if s.strip()]
    headrooms = [float(s) for s in args.headrooms.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    os.makedirs(args.out, exist_ok=True)

    n_classes = len(DEFAULT_TRAFFIC_CLASSES)

    jobs = []
    for pol in checkpoints:
        for mode in modes:
            for hr in headrooms:
                for s in seeds:
                    fn = Path(args.out) / f"{pol}__{mode}__h{hr:.2f}__s{s}.npz"
                    jobs.append((pol, mode, hr, s, fn))

    print(f"Running {len(jobs)} evaluations into {args.out}/")
    for k, (pol, mode, hr, seed, fn) in enumerate(jobs, 1):
        if fn.exists() and not args.overwrite:
            print(f"  [{k}/{len(jobs)}] {fn.name} — exists, skip")
            continue
        try:
            policy_fn = _load_policy(pol, args.model_dir, n_classes, seed,
                                     args.legacy_action)
            env = _make_env(mode, hr, args.episode_steps, seed)
            data = run_episode(env, policy_fn)
        except Exception as e:
            print(f"  [{k}/{len(jobs)}] {fn.name} — ERROR: {type(e).__name__}: {e}")
            continue
        np.savez_compressed(fn, **data)
        arr = data["arrived"].sum()
        dlv = data["delivered"].sum()
        late = data["late"].sum()
        print(f"  [{k}/{len(jobs)}] {fn.name}  "
              f"delivered={dlv}/{arr} ({100 * dlv / max(arr, 1):.1f}%)  "
              f"late={late}  reward={data['reward'].sum():.1f}")

    print(f"Done. {len(list(Path(args.out).glob('*.npz')))} files in {args.out}/")


if __name__ == "__main__":
    main()