"""Common controller interface. Every controller requests a green phase index; the safety
layer in the environment decides what is actually applied."""
from __future__ import annotations

import numpy as np

from simulation.state_collector import IntersectionInfo, Observation


class Controller:
    name = "base"

    def reset(self, info: IntersectionInfo) -> None:
        self.info = info

    def act(self, obs: Observation) -> int:
        raise NotImplementedError

    def status(self) -> dict:
        """Extra per-decision information for logs (e.g. hybrid mode)."""
        return {}


def argmax_keep(scores, current: int, margin: float = 0.0) -> int:
    """Index of the best score; keep the current phase on ties or when the gain is below `margin`."""
    scores = np.asarray(scores, dtype=float)
    best = int(np.argmax(scores))
    if scores[best] <= scores[current] + margin:
        return current
    return best
