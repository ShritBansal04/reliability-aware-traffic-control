"""Static intersection description and per-decision traffic observations."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from simulation.safety_layer import GREEN

PERMISSIVE_WEIGHT = 0.5


@dataclass
class IntersectionInfo:
    """Everything a controller may know about the junction layout (read once from SUMO)."""
    green_states: list[str]
    green_durations: list[float]             # durations in the original static program
    in_lanes: list[str]
    out_lanes: list[str]
    in_capacity: np.ndarray                  # max vehicles per incoming lane
    out_capacity: np.ndarray
    action_movements: list[list[tuple[int, int]]]  # per action: (in_lane_idx, out_lane_idx) pairs with green
    action_in_lanes: list[list[int]]         # per action: incoming lanes that get green
    speed_limit: float
    # Protected ('G') movements count fully; permissive ('g', must yield) movements count half.
    action_movement_weights: list[list[float]] = field(default_factory=list)
    action_lane_weights: np.ndarray | None = None   # shape (n_actions, n_in)

    @property
    def n_actions(self) -> int:
        return len(self.green_states)

    @property
    def n_in(self) -> int:
        return len(self.in_lanes)

    @classmethod
    def from_links(cls, green_states, green_durations, controlled_links, lane_length, vehicle_space, speed_limit):
        """controlled_links: list (one entry per signal index) of lists of (in_lane, out_lane, via)."""
        in_lanes = sorted({lk[0] for links in controlled_links for lk in links})
        out_lanes = sorted({lk[1] for links in controlled_links for lk in links})
        in_idx = {l: i for i, l in enumerate(in_lanes)}
        out_idx = {l: i for i, l in enumerate(out_lanes)}
        movements, lanes, weights = [], [], []
        for state in green_states:
            mv: dict[tuple[int, int], float] = {}
            for sig, links in enumerate(controlled_links):
                if state[sig] in GREEN:
                    w = 1.0 if state[sig] == "G" else PERMISSIVE_WEIGHT
                    for lk in links:
                        key = (in_idx[lk[0]], out_idx[lk[1]])
                        mv[key] = max(mv.get(key, 0.0), w)
            movements.append(sorted(mv))
            lanes.append(sorted({i for i, _ in mv}))
            lw = np.zeros(len(in_lanes))
            for (i, _), w in mv.items():
                lw[i] = max(lw[i], w)
            weights.append({"movement": [mv[k] for k in sorted(mv)], "lane": lw})
        cap = lambda ls: np.array([max(1.0, lane_length(l) / vehicle_space) for l in ls])
        return cls(list(green_states), list(green_durations), in_lanes, out_lanes, cap(in_lanes), cap(out_lanes),
                   movements, lanes, float(speed_limit),
                   [w["movement"] for w in weights], np.array([w["lane"] for w in weights]))


@dataclass
class Observation:
    """What a controller sees at a decision point.

    Traffic arrays come from (simulated) detectors and may be corrupted by fault injection.
    `phase` and `elapsed` are the controller's own signal state, so they are always correct.
    """
    time: float                    # current simulation time (controller clock)
    measured_at: float             # time at which the traffic measurements were taken
    in_count: np.ndarray           # vehicles on each incoming lane
    in_halting: np.ndarray         # stopped vehicles (speed < 0.1 m/s) on each incoming lane
    in_speed: np.ndarray           # mean speed on each incoming lane (m/s)
    out_count: np.ndarray          # vehicles on each outgoing lane
    phase: int
    elapsed: float
    extra: dict = field(default_factory=dict)

    def copy(self) -> "Observation":
        return replace(self, in_count=self.in_count.copy(), in_halting=self.in_halting.copy(),
                       in_speed=self.in_speed.copy(), out_count=self.out_count.copy(), extra=dict(self.extra))

    def traffic_arrays(self) -> dict[str, np.ndarray]:
        return {"in_count": self.in_count, "in_halting": self.in_halting,
                "in_speed": self.in_speed, "out_count": self.out_count}


def collect(conn, info: IntersectionInfo, phase: int, elapsed: float) -> Observation:
    """Read true lane measurements from SUMO through TraCI."""
    lane = conn.lane
    in_count = np.array([lane.getLastStepVehicleNumber(l) for l in info.in_lanes], dtype=float)
    in_halting = np.array([lane.getLastStepHaltingNumber(l) for l in info.in_lanes], dtype=float)
    # SUMO reports the lane speed limit for an empty lane, which is what a detector would show.
    in_speed = np.array([lane.getLastStepMeanSpeed(l) for l in info.in_lanes], dtype=float)
    out_count = np.array([lane.getLastStepVehicleNumber(l) for l in info.out_lanes], dtype=float)
    t = conn.simulation.getTime()
    return Observation(t, t, in_count, in_halting, in_speed, out_count, phase, elapsed)
