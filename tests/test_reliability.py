import numpy as np
import pandas as pd

from controllers.base import Controller
from controllers.hybrid_controller import HybridController
from evaluation.metrics import reliability_metrics
from reliability.fault_injection import FaultInjector
from reliability.monitor import ObservationSanitizer, ReliabilityMonitor


def monitor(cfg, info, rng=None):
    return ReliabilityMonitor(cfg["reliability"], info, rng)


def varied(make_obs, t, k):
    """A realistic observation that changes over time (so it is not stale)."""
    c = np.full(12, 3.0) + (k % 3)
    return make_obs(t=t, counts=c, halting=np.ones(12))


def test_clean_observation_reliable(cfg, info, make_obs):
    rep = monitor(cfg, info).check(make_obs())
    assert rep.status == "RELIABLE" and rep.reasons == []


def test_detects_missing_negative_implausible_delayed(cfg, info, make_obs):
    o = make_obs(); o.in_count[0] = np.nan
    assert "MISSING" in monitor(cfg, info).check(o).reasons
    o = make_obs(); o.out_count[3] = -1
    assert "INVALID_NEGATIVE" in monitor(cfg, info).check(o).reasons
    o = make_obs(); o.in_count[2] = 999
    assert "IMPLAUSIBLE" in monitor(cfg, info).check(o).reasons
    o = make_obs(); o.in_count[2] = 2.5
    assert "IMPLAUSIBLE" in monitor(cfg, info).check(o).reasons
    o = make_obs(halting=np.full(12, 5.0))  # more halting than vehicles
    assert "IMPLAUSIBLE" in monitor(cfg, info).check(o).reasons
    o = make_obs(t=200, measured_at=140)
    rep = monitor(cfg, info).check(o)
    assert "DELAYED" in rep.reasons and rep.critical


def test_detects_stale_after_n_identical(cfg, info, make_obs):
    m = monitor(cfg, info)
    n = cfg["reliability"]["stale_decisions"]
    reps = [m.check(make_obs(t=100 + 5 * i)) for i in range(n)]
    assert not reps[-2].critical and "STALE" in reps[-1].reasons
    # an empty intersection is legitimately constant
    m = monitor(cfg, info)
    reps = [m.check(make_obs(t=100 + 5 * i, counts=np.zeros(12), halting=np.zeros(12))) for i in range(n + 2)]
    assert not any(r.critical for r in reps)


def test_out_of_range(cfg, info, make_obs):
    rng = {"max_lane_count": [5.0] * 12, "max_total_count": 60.0, "max_total_halting": 30.0}
    assert not monitor(cfg, info, rng).check(make_obs()).critical
    c = np.full(12, 3.0); c[0] = 30
    rep = monitor(cfg, info, rng).check(make_obs(counts=c))
    assert "OUT_OF_RANGE" in rep.reasons and not rep.sensor_fault


def test_sanitizer_holds_last_valid_then_expires(cfg, info, make_obs):
    s = ObservationSanitizer(cfg["reliability"], info)
    m = monitor(cfg, info)
    o = make_obs(t=100)
    s.sanitize(o, m.check(o))
    bad = make_obs(t=110); bad.in_count[:6] = np.nan
    clean, cov = s.sanitize(bad, m.check(bad))
    assert cov == 1.0 and np.all(clean.in_count[:6] == 3)
    bad = make_obs(t=200); bad.in_count[:] = np.nan; bad.in_halting[:] = np.nan; bad.in_speed[:] = np.nan
    clean, cov = s.sanitize(bad, m.check(bad))
    assert cov < cfg["reliability"]["min_coverage"]


def run_injector(info, make_obs, mode, **kw):
    f = FaultInjector(mode, start=100, end=200, seed=1, **kw)
    f.reset(info)
    return f, [f.apply(make_obs(t=t, counts=np.full(12, float(t % 7)))) for t in range(0, 300, 5)]


def test_fault_modes(info, make_obs):
    f, obs = run_injector(info, make_obs, "missing", lane_fraction=0.5)
    assert np.isnan(obs[25].in_count).sum() == 6 and not np.isnan(obs[5].in_count).any()
    assert sum(on for _, on in f.log) == 20
    _, obs = run_injector(info, make_obs, "stale")
    assert all(np.array_equal(obs[k].in_count, obs[20].in_count) for k in range(20, 40))
    _, obs = run_injector(info, make_obs, "delayed", delay=60)
    assert obs[30].time - obs[30].measured_at == 60
    _, obs = run_injector(info, make_obs, "corrupt", lane_fraction=0.3)
    assert np.any((obs[25].in_count < 0) | (obs[25].in_count > 100))
    _, obs = run_injector(info, make_obs, "noise", std=6)
    assert not np.array_equal(obs[25].in_count, np.full(12, float(125 % 7)))


class StubDQN(Controller):
    name = "dqn"
    operating_range = None

    def act(self, obs):
        return 2


def test_hybrid_fallback_and_recovery(cfg, info, make_obs):
    rel = cfg["reliability"]
    h = HybridController(StubDQN(), rel, 5, 10)
    h.reset(info)
    t = 0
    for k in range(5):
        h.act(varied(make_obs, t, k)); t += 5
    assert h.mode == "DQN"
    bad = varied(make_obs, t, 0); bad.in_count[0] = np.nan
    h.act(bad); t += 5
    assert h.mode == "MAX_PRESSURE" and h.events[-1]["reasons"] == "MISSING"
    for k in range(rel["recovery_decisions"] - 1):
        h.act(varied(make_obs, t, k)); t += 5
        assert h.mode == "MAX_PRESSURE"  # still in stability period
    h.act(varied(make_obs, t, 1)); t += 5
    assert h.mode == "DQN" and h.events[-1]["to"] == "DQN"
    # severe dropout for longer than the hold age -> fixed time
    for k in range(10):
        bad = varied(make_obs, t, k)
        bad.in_count[:] = np.nan; bad.in_halting[:] = np.nan; bad.in_speed[:] = np.nan; bad.out_count[:] = np.nan
        h.act(bad); t += 5
    assert h.mode == "FIXED_TIME"


def test_reliability_metrics():
    tl = pd.DataFrame({
        "time": [0, 5, 10, 15, 20, 25, 30],
        "duration": [5] * 7,
        "mode": ["DQN", "DQN", "MAX_PRESSURE", "MAX_PRESSURE", "MAX_PRESSURE", "DQN", "DQN"],
        "sensor_alarm": [False, False, True, True, False, False, True],
        "fault_active": [False, True, True, True, False, False, False],
        "reasons": ["", "", "MISSING", "MISSING", "", "", "STALE"],
    })
    f = FaultInjector("missing", 5, 20)
    m = reliability_metrics(tl, f)
    assert m["controller_switches"] == 2 and m["fallback_duration"] == 15
    assert m["detection_rate"] == 2 / 3 and m["missed_detections"] == 1
    assert m["false_alarms"] == 1 and m["detection_delay"] == 5 and m["recovery_delay"] == 5
