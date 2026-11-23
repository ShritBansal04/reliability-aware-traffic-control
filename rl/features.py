"""State encoding, reward function and operating-range tracking for the DQN (no PyTorch needed).

State (lane-based, replaces the old 12x12 position/velocity matrices - it is smaller,
independent of lane geometry, and uses exactly the detector values the classical
controllers and the reliability monitor work with):
    per incoming lane: vehicle count / capacity, halting count / capacity, mean speed / limit
    one-hot current green phase
    elapsed green time / max_green

Reward per decision interval (weights in configs/default.json -> "reward"):
    r = - w_queue      * (mean halted vehicles per incoming lane)
        - w_wait       * (accumulated waiting time on incoming lanes, per lane, / 100 s)
        + w_throughput * (vehicles entering the junction per second)
        - w_switch     * (1 if the phase changed)
    clipped to [-clip, clip].
"""
from __future__ import annotations

import numpy as np


def state_dim(n_in_lanes: int, n_actions: int) -> int:
    return 3 * n_in_lanes + n_actions + 1


def encode_state(obs, info, max_green: float) -> np.ndarray:
    def clean(x):
        return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0)

    phase = np.zeros(info.n_actions, dtype=np.float32)
    phase[obs.phase] = 1.0
    parts = [
        clean(obs.in_count) / info.in_capacity,
        clean(obs.in_halting) / info.in_capacity,
        clean(obs.in_speed) / info.speed_limit,
        phase,
        np.array([min(obs.elapsed, max_green) / max_green], dtype=np.float32),
    ]
    return np.concatenate(parts).astype(np.float32)


def compute_reward(step_info: dict, reward_cfg: dict, n_in_lanes: int) -> float:
    duration = max(1, step_info["duration"])
    r = (
        -reward_cfg["w_queue"] * step_info["mean_queue"] / n_in_lanes
        - reward_cfg["w_wait"] * step_info["lane_waiting"] / (100.0 * n_in_lanes)
        + reward_cfg["w_throughput"] * step_info["throughput"] / duration
        - reward_cfg["w_switch"] * float(step_info["switched"])
    )
    c = reward_cfg["clip"]
    return float(np.clip(r, -c, c))


class OperatingRange:
    """Tracks the traffic conditions seen during training (the 'validated operating range').

    The reliability monitor flags states far outside this range as OUT_OF_RANGE.
    """

    def __init__(self, n_in: int):
        self.max_lane_count = np.zeros(n_in)
        self.max_total_count = 0.0
        self.max_total_halting = 0.0

    def update(self, obs) -> None:
        self.max_lane_count = np.maximum(self.max_lane_count, obs.in_count)
        self.max_total_count = max(self.max_total_count, float(obs.in_count.sum()))
        self.max_total_halting = max(self.max_total_halting, float(obs.in_halting.sum()))

    def to_dict(self) -> dict:
        return {"max_lane_count": self.max_lane_count.tolist(),
                "max_total_count": self.max_total_count,
                "max_total_halting": self.max_total_halting}
