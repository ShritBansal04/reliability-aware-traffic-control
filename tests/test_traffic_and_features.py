import numpy as np

from rl.features import compute_reward, encode_state, state_dim
from simulation.traffic_generator import MOVES, build_vehicles, generate_routes


def test_routes_reproducible_and_valid(cfg, tmp_path):
    a = generate_routes(cfg, "normal", 7, tmp_path / "a.rou.xml").read_text()
    b = generate_routes(cfg, "normal", 7, tmp_path / "b.rou.xml").read_text()
    c = generate_routes(cfg, "normal", 8, tmp_path / "c.rou.xml").read_text()
    assert a == b and a != c
    assert 'edges="N2C C2S"' in a and 'edges="N2C C2W"' in a and 'edges="N2C C2E"' in a


def test_demand_matches_config(cfg):
    veh = build_vehicles(cfg["scenarios"]["normal"], cfg["traffic"]["turning"], 3, 3600)
    per_approach = {x: sum(1 for _, ap, _ in veh if ap == x) for x in "NSEW"}
    assert all(330 < n < 470 for n in per_approach.values())  # ~400 veh/h
    lefts = sum(1 for _, _, m in veh if m == "left") / len(veh)
    assert 0.11 < lefts < 0.19


def test_surge_and_unfamiliar(cfg):
    veh = build_vehicles(cfg["scenarios"]["surge"], cfg["traffic"]["turning"], 3, 3600)
    first = sum(1 for t, _, _ in veh if t < 1188)
    middle = sum(1 for t, _, _ in veh if 1188 <= t < 2412)
    assert middle > 1.8 * first
    veh = build_vehicles(cfg["scenarios"]["unfamiliar"], cfg["traffic"]["turning"], 3, 3600)
    assert sum(1 for _, _, m in veh if m == "left") / len(veh) > 0.28
    assert set(MOVES) == {"left", "straight", "right"}


def test_fault_scenario_uses_base_demand(cfg, tmp_path):
    a = generate_routes(cfg, "fault_missing", 5, tmp_path / "f.rou.xml").read_text()
    b = generate_routes(cfg, "normal", 5, tmp_path / "n.rou.xml").read_text()
    assert a == b


def test_state_encoding(info, make_obs):
    o = make_obs(phase=2, elapsed=30)
    o.in_count[0] = np.nan
    s = encode_state(o, info, 60)
    assert s.shape == (state_dim(12, 4),) and np.isfinite(s).all()
    assert s[36 + 2] == 1 and s[-1] == 0.5


def test_reward_prefers_short_queues(cfg):
    base = {"duration": 5, "mean_queue": 5, "lane_waiting": 100, "throughput": 3, "switched": False}
    worse = dict(base, mean_queue=40, lane_waiting=2000)
    switch = dict(base, switched=True)
    r = lambda x: compute_reward(x, cfg["reward"], 12)
    assert r(base) > r(worse) and r(base) > r(switch)
    assert abs(r(dict(base, mean_queue=1e6))) <= cfg["reward"]["clip"]
