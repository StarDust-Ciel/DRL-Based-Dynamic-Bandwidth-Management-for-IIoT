from dataclasses import dataclass, field
from typing import Optional
import numpy as np


import gymnasium as gym
from gymnasium import spaces

# 1. Traffic class definitions

@dataclass
class TrafficClassConfig:
    
    name: str
    weight: float            
    packet_size_bytes: int
    base_rate_pps: float      
    deadline_s: float         
    max_queue_packets: int    
    burst_multiplier: float   
    phase_profile: tuple = ()
    burst_multiplier_by_mode: dict = field(default_factory=dict)


def _normalized(kbps):
    """Turn a measured load profile into relative multipliers with mean 1.0."""
    arr = np.asarray(kbps, dtype=float)
    return tuple(float(x) for x in (arr / arr.mean()).round(3))

_CONTROL_PROFILE = _normalized([594, 335, 292, 340, 278, 255, 232, 91, 56, 45])
_MONITORING_PROFILE = _normalized([563, 498, 382, 404, 429, 271, 317, 159, 57, 44])

DEFAULT_TRAFFIC_CLASSES = [
    TrafficClassConfig(
        name="control",           
        weight=3.0,
        packet_size_bytes=68,
        base_rate_pps=463.0,
        deadline_s=0.005,          
        max_queue_packets=47,      
        burst_multiplier=1.14,
        phase_profile=_CONTROL_PROFILE,
        burst_multiplier_by_mode={"moderate": 1.06, "severe": 1.14, "stress": 4.0},
    ),
    TrafficClassConfig(
        name="monitoring",         
        weight=1.5,
        packet_size_bytes=149,
        base_rate_pps=262.0,
        deadline_s=0.100,          
        max_queue_packets=27,
        burst_multiplier=1.30,
        phase_profile=_MONITORING_PROFILE,
        burst_multiplier_by_mode={"moderate": 1.21, "severe": 1.30, "stress": 3.0},
    ),
    TrafficClassConfig(
        name="background",         
        weight=1.0,
        packet_size_bytes=146,
        base_rate_pps=323.0,
        deadline_s=0.500,          
        max_queue_packets=33,
        burst_multiplier=11.7,
        phase_profile=(),
        burst_multiplier_by_mode={"moderate": 2.59, "severe": 11.7, "stress": 2.0},
    ),
]

def _default_total_bandwidth_bps(classes, headroom=1.3):
   
    baseline_bps = sum(c.base_rate_pps * c.packet_size_bytes * 8 for c in classes)
    return baseline_bps * headroom


# 2. Per-class runtime state (queue, burst status, rolling history)

class _ClassState:
    """Everything that changes step to step for one traffic class."""


    def __init__(self, cfg: TrafficClassConfig, history_len: int):
        self.cfg = cfg
        self.history_len = history_len
        self.queue = []  
        self.burst_steps_remaining = 0
        self.credit_bytes = 0.0  
        self.phase_mult = 1.0   
        self.burst_mult = cfg.burst_multiplier 
        self.reset_stats()
        self.history = np.zeros((history_len, N_FEATURES_PER_CLASS), dtype=np.float32)


    def reset_stats(self):
        self.last_arrived = 0
        self.last_delivered = 0
        self.last_lost = 0
        self.last_deadline_violations = 0
        self.last_latency_sum = 0.0


    def current_rate(self):
        rate = self.cfg.base_rate_pps * self.phase_mult
        if self.burst_steps_remaining > 0:
            rate *= self.burst_mult
        return rate

MAX_CREDIT_PACKETS = 4
N_FEATURES_PER_CLASS = 5

# 3. The environment

class IIoTBandwidthEnv(gym.Env):


    metadata = {"render_modes": ["human"]}


    def __init__(
        self,
        traffic_classes=None,
        total_bandwidth_bps: Optional[float] = None,
        step_duration_s: float = 0.001,  
                                          
        history_len: int = 5,
        max_steps: int = 10_000,         
        burst_mode: str = "moderate",
        burst_rate_per_s: float = 0.2,        
                                                
        burst_duration_s=(0.2, 0.6),           
        cycle_s: float = 0.1017,               
        cyclic: bool = True,
        loss_penalty: float = 1.0,
        deadline_penalty: float = 1.5,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__()


        self.classes_cfg = traffic_classes if traffic_classes is not None else DEFAULT_TRAFFIC_CLASSES
        self.num_classes = len(self.classes_cfg)


        min_deadline = min(c.deadline_s for c in self.classes_cfg)
        if step_duration_s >= min_deadline:
            raise ValueError(
                f"step_duration_s ({step_duration_s * 1000:.2f} ms) must be smaller "
                f"than the tightest class deadline ({min_deadline * 1000:.2f} ms), "
                f"or that class can never be delivered on time by construction. "
                f"Reduce step_duration_s (ideally to a few times smaller than the "
                f"tightest deadline)."
            )
        self.total_bandwidth_bps = (
            total_bandwidth_bps
            if total_bandwidth_bps is not None
            else _default_total_bandwidth_bps(self.classes_cfg)
        )
        self.step_duration_s = step_duration_s
        self.history_len = history_len
        self.max_steps = max_steps
        self.cycle_s = cycle_s
        self.cyclic = cyclic
        self.loss_penalty = loss_penalty
        self.deadline_penalty = deadline_penalty
        self.render_mode = render_mode


        severe = dict(
            prob=burst_rate_per_s * 2.5 * step_duration_s,
            dur=(
                max(1, round(burst_duration_s[0] * 2 / step_duration_s)),
                max(1, round(burst_duration_s[1] * 2 / step_duration_s)),
            ),
        )
        self._burst_mode_settings = {
            "off":      dict(prob=0.0, dur=(0, 0)),
            "moderate": dict(
                prob=burst_rate_per_s * step_duration_s,
                dur=(
                    max(1, round(burst_duration_s[0] / step_duration_s)),
                    max(1, round(burst_duration_s[1] / step_duration_s)),
                ),
            ),
            "severe": severe,
            "stress": dict(severe),
        }
        self.states = None  
        self.set_burst_mode(burst_mode)


        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_classes,), dtype=np.float32
        )
        obs_dim = self.history_len * self.num_classes * N_FEATURES_PER_CLASS
        self.observation_space = spaces.Box(
            low=0.0, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )


        self._np_random = np.random.default_rng(seed)
        self.sim_time = 0.0
        self.steps_taken = 0


    # public config helper 


    def set_burst_mode(self, mode: str):
        if mode not in self._burst_mode_settings:
            raise ValueError(f"burst_mode must be one of {list(self._burst_mode_settings)}")
        self.burst_mode = mode
        self._burst_prob = self._burst_mode_settings[mode]["prob"]
        self._burst_dur_range = self._burst_mode_settings[mode]["dur"]
        for cs in (self.states or []):
            cs.burst_mult = self._burst_mult_for(cs.cfg)


    def _burst_mult_for(self, cfg):
        return cfg.burst_multiplier_by_mode.get(self.burst_mode, cfg.burst_multiplier)


    # Gymnasium API 

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np.random.default_rng(seed)


        self.sim_time = 0.0
        self.steps_taken = 0
        self.states = [_ClassState(cfg, self.history_len) for cfg in self.classes_cfg]
        for cs in self.states:
            cs.burst_mult = self._burst_mult_for(cs.cfg)


        obs = self._get_obs()
        info = {"burst_mode": self.burst_mode}
        return obs, info


    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(self.num_classes)
        shares = self._normalize_action(action)
        allocated_bps = shares * self.total_bandwidth_bps


        per_class_metrics = []
        total_bytes_sent = 0


        for i, cs in enumerate(self.states):
            cs.phase_mult = self._phase_multiplier(cs.cfg)
            self._maybe_start_or_continue_burst(cs)
            arrived = self._generate_arrivals(cs)
            delivered, lost, deadline_violations, latency_sum, bytes_sent = self._serve_queue(
                cs, allocated_bps[i]
            )
            cs.last_arrived = arrived
            cs.last_delivered = delivered
            cs.last_lost = lost
            cs.last_deadline_violations = deadline_violations
            cs.last_latency_sum = latency_sum
            total_bytes_sent += bytes_sent


            per_class_metrics.append(dict(
                name=cs.cfg.name,
                arrived=arrived,
                delivered=delivered,
                lost=lost,
                deadline_violations=deadline_violations,
                avg_latency_ms=(latency_sum / delivered * 1000.0) if delivered > 0 else 0.0,
                throughput_pps=delivered / self.step_duration_s,
                queue_len=len(cs.queue),
                allocated_bps=allocated_bps[i],
            ))


        reward = self._compute_reward()
        self._push_history()


        self.sim_time += self.step_duration_s
        self.steps_taken += 1


        obs = self._get_obs()
        terminated = False  
        truncated = self.steps_taken >= self.max_steps
        utilization = total_bytes_sent * 8 / (self.total_bandwidth_bps * self.step_duration_s)
        info = {
            "sim_time": self.sim_time,
            "bandwidth_utilization": utilization,
            "allocation_shares": shares.tolist(),
            "classes": per_class_metrics,
        }
        return obs, reward, terminated, truncated, info


    def render(self):
        if self.render_mode != "human" or self.states is None:
            return
        line = f"t={self.sim_time:6.2f}s | "
        for cs in self.states:
            line += (
                f"[{cs.cfg.name}: q={len(cs.queue):3d} "
                f"deliv={cs.last_delivered:3d} lost={cs.last_lost:2d} "
                f"late={cs.last_deadline_violations:2d}] "
            )
        print(line)


    def close(self):
        pass


    #  internals 


    def _normalize_action(self, action):
        action = np.clip(action, 0.0, None)
        total = action.sum()
        if total < 1e-8:
            return np.ones(self.num_classes) / self.num_classes
        return action / total


    def _phase_multiplier(self, cfg):

        prof = cfg.phase_profile
        if not self.cyclic or not prof:
            return 1.0
        frac = (self.sim_time % self.cycle_s) / self.cycle_s
        return prof[min(int(frac * len(prof)), len(prof) - 1)]


    def _maybe_start_or_continue_burst(self, cs: _ClassState):
        if cs.burst_steps_remaining > 0:
            cs.burst_steps_remaining -= 1
        elif self._burst_prob > 0 and self._np_random.random() < self._burst_prob:
            lo, hi = self._burst_dur_range
            cs.burst_steps_remaining = int(self._np_random.integers(lo, hi + 1))


    def _generate_arrivals(self, cs: _ClassState):
        rate = cs.current_rate()
        expected = rate * self.step_duration_s
        n_new = int(self._np_random.poisson(expected))
        room = max(0, cs.cfg.max_queue_packets - len(cs.queue))
        accepted = min(n_new, room)
        dropped_on_arrival = n_new - accepted
        for _ in range(accepted):
            cs.queue.append(self.sim_time)
        cs._dropped_on_arrival = dropped_on_arrival  
        return n_new


    def _serve_queue(self, cs: _ClassState, allocated_bps: float):
        cs.credit_bytes += (allocated_bps * self.step_duration_s) / 8.0
        cs.credit_bytes = min(cs.credit_bytes, MAX_CREDIT_PACKETS * cs.cfg.packet_size_bytes)


        delivered = 0
        deadline_violations = 0
        latency_sum = 0.0
        bytes_sent = 0
        t_end = self.sim_time + self.step_duration_s

        while cs.queue and (t_end - cs.queue[0]) > cs.cfg.deadline_s:
            cs.queue.pop(0)
            deadline_violations += 1


        capacity_packets = int(cs.credit_bytes // cs.cfg.packet_size_bytes)


        n_to_serve = min(capacity_packets, len(cs.queue))
        for _ in range(n_to_serve):
            arrival_time = cs.queue.pop(0)
            wait = t_end - arrival_time
            delivered += 1  
            latency_sum += wait
            bytes_sent += cs.cfg.packet_size_bytes

        cs.credit_bytes -= n_to_serve * cs.cfg.packet_size_bytes


        lost = getattr(cs, "_dropped_on_arrival", 0)
        return delivered, lost, deadline_violations, latency_sum, bytes_sent


    def _compute_reward(self):
        total_weight = sum(c.weight for c in self.classes_cfg)
        reward = 0.0
        for cs in self.states:
            arrived = max(cs.last_arrived, 1)  
            delivered_frac = cs.last_delivered / arrived
            loss_frac = cs.last_lost / arrived
            violation_frac = cs.last_deadline_violations / arrived
            class_reward = (
                delivered_frac
                - self.loss_penalty * loss_frac
                - self.deadline_penalty * violation_frac
            )
            reward += (cs.cfg.weight / total_weight) * class_reward
        return float(reward)


    def _push_history(self):
        for cs in self.states:
            arrived = max(cs.last_arrived, 1)
            feat = np.array([
                cs.last_delivered / arrived,                     
                len(cs.queue) / cs.cfg.max_queue_packets,          
                cs.last_lost / arrived,                           
                cs.last_deadline_violations / arrived,            
                cs.current_rate() / cs.cfg.base_rate_pps,         
            ], dtype=np.float32)
            cs.history = np.roll(cs.history, shift=-1, axis=0)
            cs.history[-1] = feat


    def _get_obs(self):
        parts = [cs.history.flatten() for cs in self.states]
        return np.concatenate(parts).astype(np.float32)


# 4. Static baseline policy (for the Phase 3 "static vs. PPO" comparison)

class FixedPriorityAllocator:

    def __init__(self, classes_cfg=None, shares=None):
        classes_cfg = classes_cfg if classes_cfg is not None else DEFAULT_TRAFFIC_CLASSES
        if shares is not None:
            self.shares = np.array(shares, dtype=np.float32)
        else:
            loads = np.array([c.base_rate_pps * c.packet_size_bytes for c in classes_cfg])
            self.shares = (loads / loads.sum()).astype(np.float32)


    def __call__(self, obs=None):
        return self.shares


# 5. Optional Gymnasium registration (only runs if you call register_env())

def register_env():
    from gymnasium.envs.registration import register
    register(id="IIoTBandwidth-v0", entry_point="network_simulator:IIoTBandwidthEnv")


# 6. Live monitoring wrapper

class PeriodicStatsWrapper(gym.Wrapper):

    def __init__(self, env, print_every_s: float = 10.0, label: str = ""):
        super().__init__(env)
        self.print_every_s = print_every_s
        self.label = label
        self._window_start_time = 0.0
        self._window_reward = 0.0
        self._totals = None


    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._window_start_time = 0.0
        self._window_reward = 0.0
        self._totals = {c.name: dict(arrived=0, delivered=0, lost=0, late=0)
                        for c in self.env.unwrapped.classes_cfg}
        return obs, info


    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._window_reward += reward
        for m in info["classes"]:
            d = self._totals[m["name"]]
            d["arrived"] += m["arrived"]
            d["delivered"] += m["delivered"]
            d["lost"] += m["lost"]
            d["late"] += m["deadline_violations"]


        sim_time = info["sim_time"]
        due = (sim_time - self._window_start_time) >= self.print_every_s
        if due or terminated or truncated:
            self._print_window(sim_time)
            self._window_start_time = sim_time
            self._window_reward = 0.0
            for d in self._totals.values():
                for k in d:
                    d[k] = 0


        return obs, reward, terminated, truncated, info


    def _print_window(self, sim_time):
        tag = f"[{self.label}] " if self.label else ""
        print(f"{tag}t={sim_time:7.2f}s  window_reward={self._window_reward:8.2f}")
        for name, d in self._totals.items():
            pct = (d["delivered"] / d["arrived"] * 100) if d["arrived"] else 0.0
            print(f"    {name:16s} arrived={d['arrived']:5d}  delivered={d['delivered']:5d} "
                  f"({pct:5.1f}%)  lost={d['lost']:4d}  deadline_violations={d['late']:4d}")


# 7. Quick smoke test / usage example


def _run_and_summarize(policy_fn, label, burst_mode="moderate", steps=10_000, seed=0, show_render=False):

    env = IIoTBandwidthEnv(burst_mode=burst_mode, max_steps=steps,
                            render_mode="human" if show_render else None)
    obs, info = env.reset(seed=seed)
    totals = {c.name: dict(arrived=0, delivered=0, lost=0, late=0) for c in env.classes_cfg}
    episode_reward = 0.0


    for t in range(steps):
        action = policy_fn(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        if show_render and t % 500 == 0:
            env.render()
        for m in info["classes"]:
            d = totals[m["name"]]
            d["arrived"] += m["arrived"]
            d["delivered"] += m["delivered"]
            d["lost"] += m["lost"]
            d["late"] += m["deadline_violations"]
        if terminated or truncated:
            break


    print(f"\n--- {label} | burst_mode={burst_mode} | {steps} steps "
          f"(= {steps * env.step_duration_s:.2f}s simulated) | reward={episode_reward:.1f} ---")
    for name, d in totals.items():
        pct = (d["delivered"] / d["arrived"] * 100) if d["arrived"] else 0.0
        print(f"  {name:16s} arrived={d['arrived']:5d}  delivered={d['delivered']:5d} ({pct:5.1f}%)  "
              f"lost={d['lost']:4d}  deadline_violations={d['late']:4d}")
    return episode_reward




if __name__ == "__main__":
    def random_policy(env, obs):
        return env.action_space.sample()


    static_policy = FixedPriorityAllocator()
    def static_policy_fn(env, obs):
        return static_policy(obs)


    _run_and_summarize(random_policy, "Random policy", burst_mode="off")
    for mode in ("off", "moderate", "severe", "stress"):
        _run_and_summarize(static_policy_fn, "Static allocation (baseline)",
                           burst_mode=mode, steps=30_000)
