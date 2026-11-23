"""Controlled observation fault injection with ground truth.

Faults affect only what controllers *see*; SUMO and all metrics keep using true data.
Modes (active during [start, end) simulation seconds):
    missing   affected lanes report NaN (detector dropout)
    stale     affected lanes keep reporting the values from the moment the fault started
    delayed   every reading is `delay` seconds old (measured_at shows the true age)
    noise     integer Gaussian noise (std vehicles) added to counts, speed noise added too;
              values are not clipped, so some readings become negative/implausible and some stay plausible
    corrupt   affected lanes report random garbage (-1, 999, or 5x lane capacity)
    none      no fault
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

MODES = ("none", "missing", "stale", "delayed", "noise", "corrupt")


class FaultInjector:
    def __init__(self, mode: str = "none", start: float = 0, end: float = 0, lane_fraction: float = 1.0,
                 delay: float = 60, std: float = 6.0, seed: int = 0):
        if mode not in MODES:
            raise ValueError(f"Unknown fault mode {mode!r}; choose from {MODES}")
        self.mode, self.start, self.end = mode, float(start), float(end)
        self.lane_fraction, self.delay, self.std, self.seed = lane_fraction, float(delay), float(std), seed

    @classmethod
    def from_config(cls, cfg: dict, fault_name: str, horizon: int, seed: int) -> "FaultInjector":
        f = cfg["faults"]
        spec = dict(f["types"][fault_name])
        a, b = f["window_frac"]
        return cls(spec.pop("mode"), a * horizon, b * horizon, seed=seed, **spec)

    def reset(self, info) -> None:
        self.info = info
        self.rng = np.random.default_rng(self.seed)
        pick = lambda n: self.rng.choice(n, size=max(1, math.ceil(self.lane_fraction * n)), replace=False)
        self.in_lanes = pick(len(info.in_lanes))
        self.out_lanes = pick(len(info.out_lanes))
        self.history: deque = deque()
        self.frozen = None
        self.log: list[tuple[float, bool]] = []   # ground truth (time, fault active)

    def active(self, t: float) -> bool:
        return self.mode != "none" and self.start <= t < self.end

    def apply(self, obs):
        t = obs.time
        self.history.append(obs.copy())
        while self.history and self.history[0].time < t - self.delay - 10:
            self.history.popleft()
        on = self.active(t)
        self.log.append((t, on))
        if not on:
            self.frozen = None
            return obs

        out = obs.copy()
        lanes = {"in_count": self.in_lanes, "in_halting": self.in_lanes,
                 "in_speed": self.in_lanes, "out_count": self.out_lanes}
        if self.mode == "missing":
            for a, idx in lanes.items():
                getattr(out, a)[idx] = np.nan
        elif self.mode == "stale":
            if self.frozen is None:
                self.frozen = obs.copy()
            for a, idx in lanes.items():
                getattr(out, a)[idx] = getattr(self.frozen, a)[idx]
        elif self.mode == "delayed":
            old = next((h for h in reversed(self.history) if h.time <= t - self.delay), self.history[0])
            for a in lanes:
                setattr(out, a, getattr(old, a).copy())
            out.measured_at = old.time
        elif self.mode == "noise":
            for a, idx in lanes.items():
                arr = getattr(out, a)
                if a == "in_speed":
                    arr[idx] += self.rng.normal(0, self.std * 0.5, len(idx))
                else:
                    arr[idx] += np.round(self.rng.normal(0, self.std, len(idx)))
        elif self.mode == "corrupt":
            for a, idx in lanes.items():
                arr = getattr(out, a)
                cap = self.info.out_capacity if a == "out_count" else self.info.in_capacity
                choices = np.stack([np.full(len(cap), -1.0), np.full(len(cap), 999.0), cap * 5])
                pick = self.rng.integers(0, 3, len(idx))
                arr[idx] = choices[pick, idx]
        return out
