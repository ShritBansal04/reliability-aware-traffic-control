"""Max-Pressure controller (Varaiya 2013), used as a baseline and as the hybrid fallback.

Movement pressure  = vehicles on the upstream (incoming) lane - vehicles on the downstream
(outgoing) lane, each normalised by lane capacity. Phase pressure = weighted sum over the
distinct movements that the phase gives green (protected 'G' = 1, permissive 'g' = 0.5,
because a permissive left turn must yield to oncoming traffic). The phase with the highest pressure is requested;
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
        return np.array([sum(w * (up[i] - down[o]) for (i, o), w in zip(mv, ws))
                         for mv, ws in zip(self.info.action_movements, self.info.action_movement_weights)])

    def act(self, obs) -> int:
        return argmax_keep(self.phase_pressures(obs), obs.phase, self.margin)
