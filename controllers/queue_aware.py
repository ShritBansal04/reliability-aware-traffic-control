"""Queue-aware baseline: give green to the phase whose incoming lanes hold the most stopped vehicles.

A small margin avoids switching for a one-vehicle difference. Minimum/maximum green and the
clearance intervals are enforced by the safety layer.
"""
from __future__ import annotations

import numpy as np

from controllers.base import Controller, argmax_keep


class QueueAwareController(Controller):
    name = "queue_aware"

    def __init__(self, margin: float = 2.0):
        self.margin = margin

    def phase_queues(self, obs) -> np.ndarray:
        q = np.nan_to_num(obs.in_halting, nan=0.0)
        return self.info.action_lane_weights @ q   # permissive lanes count half

    def act(self, obs) -> int:
        return argmax_keep(self.phase_queues(obs), obs.phase, self.margin)
