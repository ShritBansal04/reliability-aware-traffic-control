"""Controller factory."""
from __future__ import annotations

CONTROLLERS = ("fixed_time", "queue_aware", "max_pressure", "dqn", "hybrid")


def make_controller(name: str, cfg: dict, model_path: str | None = None):
    sim = cfg["simulation"]
    if name == "fixed_time":
        from controllers.fixed_time import FixedTimeController
        return FixedTimeController(decision_interval=sim["decision_interval"], min_green=sim["min_green"])
    if name == "queue_aware":
        from controllers.queue_aware import QueueAwareController
        return QueueAwareController()
    if name == "max_pressure":
        from controllers.max_pressure import MaxPressureController
        return MaxPressureController()
    if name in ("dqn", "hybrid"):
        from controllers.dqn_controller import DQNController
        path = model_path or cfg["experiments"]["model"]
        dqn = DQNController(path, sim["max_green"])
        if name == "dqn":
            return dqn
        from controllers.hybrid_controller import HybridController
        return HybridController(dqn, cfg["reliability"], sim["decision_interval"], sim["min_green"])
    raise ValueError(f"Unknown controller {name!r}; choose from {CONTROLLERS}")
