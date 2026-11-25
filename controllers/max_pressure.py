"""Max-Pressure controller (Varaiya 2013), used as a baseline and as the hybrid fallback.

Lane pressure = occupancy of an incoming lane - mean occupancy of the outgoing lanes it feeds
in that phase (occupancy = vehicles / lane capacity). Phase pressure = weighted sum over the
incoming lanes the phase serves (protected 'G' = 1, permissive 'g' = 0.5, because a permissive
left turn must yield to oncoming traffic). Pressure is computed per lane rather than per
movement so that a shared right+straight lane is not counted twice. The phase with the highest pressure is requested;
ties keep the current phase. Timing and clearance constraints come from the safety layer.
"""
from __future__ import annotations

import numpy as np

from controllers.base import Controller, argmax_keep


class MaxPressureController(Controller):
    name = "max_pressure"

    def __init__(self, margin: float = 0.0):
        self.margin = margin

    def phase_pressures(self, obs) -> np.ndarray:
        up = np.nan_to_num(obs.in_count, nan=0.0) / self.info.in_capacity
        down = np.nan_to_num(obs.out_count, nan=0.0) / self.info.out_capacity
        out = []
        for a, mv in enumerate(self.info.action_movements):
            outs: dict[int, list[int]] = {}
            for i, o in mv:
                outs.setdefault(i, []).append(o)
            lw = self.info.action_lane_weights[a]
            out.append(sum(lw[i] * (up[i] - down[os].mean()) for i, os in outs.items()))
        return np.array(out)

    def act(self, obs) -> int:
        return argmax_keep(self.phase_pressures(obs), obs.phase, self.margin)
