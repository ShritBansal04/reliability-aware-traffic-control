"""Hybrid controller: DQN when observations are reliable, Max-Pressure fallback otherwise.

Modes:
    DQN            observations reliable and stable
    MAX_PRESSURE   a critical reliability condition was detected (or we are still inside the
                   recovery/stability period); Max-Pressure runs on the sanitised observation
    FIXED_TIME     the sanitised observation covers too few lanes for Max-Pressure
                   (coverage < min_coverage), so a data-free fixed-time plan is used

Hysteresis: after the data becomes reliable again, the controller stays in fallback until
`recovery_decisions` consecutive reliable decisions have been seen, then returns to DQN.
Every mode change is recorded with its time and reasons.
"""
from __future__ import annotations

from controllers.base import Controller
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from reliability.monitor import ObservationSanitizer, ReliabilityMonitor

DQN, MP, FT = "DQN", "MAX_PRESSURE", "FIXED_TIME"


class HybridController(Controller):
    name = "hybrid"

    def __init__(self, dqn_controller, rel_cfg: dict, decision_interval: int, min_green: int):
        self.dqn = dqn_controller
        self.mp = MaxPressureController()
        self.ft = FixedTimeController(decision_interval=decision_interval, min_green=min_green)
        self.cfg = rel_cfg

    def reset(self, info):
        super().reset(info)
        for c in (self.dqn, self.mp, self.ft):
            c.reset(info)
        self.monitor = ReliabilityMonitor(self.cfg, info, getattr(self.dqn, "operating_range", None))
        self.sanitizer = ObservationSanitizer(self.cfg, info)
        self.mode = DQN
        self.stable = 0
        self.events: list[dict] = []
        self.report = None
        self.coverage = 1.0

    def act(self, obs) -> int:
        rep = self.monitor.check(obs)
        clean, self.coverage = self.sanitizer.sanitize(obs, rep)
        self.report = rep
        prev = self.mode

        if rep.critical:
            self.stable = 0
            self.mode = MP if self.coverage >= self.cfg["min_coverage"] else FT
        else:
            self.stable += 1
            if self.mode != DQN:
                self.mode = DQN if self.stable >= self.cfg["recovery_decisions"] else MP

        if self.mode != prev:
            self.events.append({"time": obs.time, "from": prev, "to": self.mode,
                                "reasons": "|".join(rep.reasons) or "recovered"})

        if self.mode == DQN:
            return self.dqn.act(obs)
        if self.mode == MP:
            return self.mp.act(clean)
        return self.ft.act(obs)

    def status(self) -> dict:
        r = self.report
        return {"mode": self.mode, "reliability": r.status if r else "RELIABLE",
                "reasons": "|".join(r.reasons) if r else "", "sensor_alarm": bool(r and r.sensor_fault),
                "coverage": round(self.coverage, 3)}
