"""Reliability monitor: decides whether an observation can be trusted, and records why.

Checks (each produces a reason code):
    MISSING           any non-finite value (NaN / inf) - detector dropout
    INVALID_NEGATIVE  negative counts or speeds
    IMPLAUSIBLE       physically impossible values: non-integer counts, counts above lane
                      capacity (with margin), more halting than present vehicles, speed far
                      above the limit
    DELAYED           measurements older than `max_delay` seconds
    STALE             identical non-empty traffic readings for `stale_decisions` decisions in a row
    OUT_OF_RANGE      traffic well outside the range seen during DQN training (unfamiliar demand)

Sensor reasons are always critical. OUT_OF_RANGE is critical only if
`ood_triggers_fallback` is true, so unfamiliar demand and sensor faults can be studied separately.

The sanitizer turns an unreliable observation into the best usable input for the fallback:
invalid lane values are replaced by the last valid value if it is recent enough
(`max_hold_age`); `coverage` reports the fraction of lane values that are usable. If coverage
falls below `min_coverage`, Max-Pressure has too little trustworthy data and the hybrid
controller uses fixed-time control instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SENSOR_REASONS = ("MISSING", "INVALID_NEGATIVE", "IMPLAUSIBLE", "DELAYED", "STALE")
OOD_REASON = "OUT_OF_RANGE"
ARRAYS = ("in_count", "in_halting", "in_speed", "out_count")


@dataclass
class ReliabilityReport:
    time: float
    reasons: list[str] = field(default_factory=list)
    critical: bool = False
    stale_since: float | None = None

    @property
    def status(self) -> str:
        return "UNRELIABLE" if self.critical else "RELIABLE"

    @property
    def sensor_fault(self) -> bool:
        return any(r in SENSOR_REASONS for r in self.reasons)


def _valid_mask(name: str, values: np.ndarray, info, cfg) -> np.ndarray:
    """Per-lane validity of one detector array."""
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(values) & (values >= 0)
        if name == "in_speed":
            ok &= values <= info.speed_limit * cfg["speed_margin"]
        else:
            cap = info.out_capacity if name == "out_count" else info.in_capacity
            ok &= values <= cap * cfg["capacity_margin"]
            ok &= np.abs(values - np.round(values)) < 1e-6
    return ok


class ReliabilityMonitor:
    def __init__(self, cfg: dict, info, operating_range: dict | None = None):
        self.cfg, self.info, self.range = cfg, info, operating_range
        self.reset()

    def reset(self):
        self._prev = None
        self._same = 0
        self._same_since = None

    def check(self, obs) -> ReliabilityReport:
        cfg, info = self.cfg, self.info
        rep = ReliabilityReport(time=obs.time)
        arrays = obs.traffic_arrays()
        values = np.concatenate([arrays[a] for a in ARRAYS])

        if not np.all(np.isfinite(values)):
            rep.reasons.append("MISSING")
        with np.errstate(invalid="ignore"):
            if np.any(values < 0):
                rep.reasons.append("INVALID_NEGATIVE")
        implausible = any(
            not _valid_mask(a, np.where(np.isfinite(arrays[a]) & (arrays[a] >= 0), arrays[a], 0.0), info, cfg).all()
            for a in ARRAYS
        )
        with np.errstate(invalid="ignore"):
            implausible |= bool(np.any(obs.in_halting > obs.in_count + 1e-6))
        if implausible:
            rep.reasons.append("IMPLAUSIBLE")
        if obs.time - obs.measured_at > cfg["max_delay"]:
            rep.reasons.append("DELAYED")

        # stale: the same non-empty reading repeated for several decisions
        if self._prev is not None and np.array_equal(values, self._prev, equal_nan=True):
            self._same += 1
        else:
            self._same, self._same_since = 0, obs.time
        self._prev = values.copy()
        nonempty = np.nansum(np.abs(obs.in_count)) > 0
        if self._same >= cfg["stale_decisions"] - 1 and nonempty:
            rep.reasons.append("STALE")
            rep.stale_since = self._same_since

        # unfamiliar traffic: only meaningful when the sensor data itself is valid
        if self.range and not rep.sensor_fault:
            f = cfg["ood_factor"]
            lane_max = np.maximum(np.asarray(self.range["max_lane_count"]), 1.0)
            if (np.any(obs.in_count > f * lane_max)
                    or obs.in_count.sum() > f * max(self.range["max_total_count"], 1.0)
                    or obs.in_halting.sum() > f * max(self.range["max_total_halting"], 1.0)):
                rep.reasons.append(OOD_REASON)

        rep.critical = rep.sensor_fault or (OOD_REASON in rep.reasons and cfg["ood_triggers_fallback"])
        return rep


class ObservationSanitizer:
    """Builds the best trustworthy observation for the fallback controller."""

    def __init__(self, cfg: dict, info):
        self.cfg, self.info = cfg, info
        self.last = {a: None for a in ARRAYS}       # last valid value per lane
        self.last_t = {a: None for a in ARRAYS}     # when it was measured

    def sanitize(self, obs, report: ReliabilityReport):
        """Return (clean observation, coverage in [0, 1])."""
        cfg, hold = self.cfg, self.cfg["max_hold_age"]
        clean = obs.copy()
        arrays = obs.traffic_arrays()

        # whole-observation problems: data is old (delayed) or frozen (stale)
        if "DELAYED" in report.reasons or "STALE" in report.reasons:
            since = report.stale_since if "STALE" in report.reasons else obs.measured_at
            age = obs.time - (since if since is not None else obs.measured_at)
            if age > hold:
                return clean, 0.0
            return clean, 1.0  # old but recent enough to use as-is

        usable, total = 0, 0
        for a in ARRAYS:
            vals = arrays[a]
            ok = _valid_mask(a, vals, self.info, cfg)
            if self.last[a] is None:
                self.last[a] = np.zeros_like(vals)
                self.last_t[a] = np.full(len(vals), -np.inf)
            self.last[a][ok] = vals[ok]
            self.last_t[a][ok] = obs.measured_at
            fresh = (obs.time - self.last_t[a]) <= hold
            out = np.where(ok, vals, np.where(fresh, self.last[a], 0.0))
            setattr(clean, a, out.astype(float))
            usable += int((ok | fresh).sum())
            total += len(vals)
        return clean, usable / max(total, 1)
