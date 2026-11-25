import numpy as np

from conftest import GREENS, lane_index
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.queue_aware import QueueAwareController
from simulation.safety_layer import SafetyLayer


def safety():
    return SafetyLayer(GREENS, yellow_time=3, all_red_time=1, min_green=10, max_green=60)


def test_layout_parsed(info):
    assert info.n_actions == 4 and info.n_in == 12 and len(info.out_lanes) == 12
    # N-S through phase gives green to all N and S incoming lanes
    assert {info.in_lanes[i][0] for i in info.action_in_lanes[0]} == {"N", "S"}
    assert all(info.in_lanes[i].endswith("_2") for i in info.action_in_lanes[1])


def test_min_green_blocks_switch():
    d = safety().resolve(current=0, elapsed=5, requested=2)
    assert d.action == 0 and d.override == "min_green"


def test_switch_allowed_after_min_green():
    d = safety().resolve(current=0, elapsed=10, requested=2)
    assert d.action == 2 and d.override is None


def test_invalid_action_rejected():
    for bad in (-1, 4, None, "x"):
        assert safety().resolve(0, 30, bad).override == "invalid_action"


def test_max_green_forces_switch():
    d = safety().resolve(current=0, elapsed=60, requested=0)
    assert d.action == 1 and d.override == "max_green"


def test_transition_has_yellow_and_all_red_and_is_safe():
    s = safety()
    seq = s.transition(0, 2)
    assert [d for _, d in seq] == [3, 1]
    yellow, all_red = seq[0][0], seq[1][0]
    for i, c in enumerate(GREENS[0]):
        if c in "Gg":
            assert yellow[i] == "y"
    assert set(all_red) == {"r"}
    assert all(s.is_safe(st) for st, _ in seq)
    assert s.transition(1, 1) == []


def test_conflicting_state_is_unsafe():
    s = safety()
    conflict = "GGGgGGGgrrrrrrrr"  # N through and E through together
    assert not s.is_safe(conflict)
    assert all(s.is_safe(g) for g in GREENS)


def test_fixed_time_cycles(info, make_obs):
    c = FixedTimeController(decision_interval=5, min_green=10)
    c.reset(info)
    assert c.durations == [30, 10, 30, 10]
    assert c.act(make_obs(phase=0, elapsed=25)) == 0
    assert c.act(make_obs(phase=0, elapsed=30)) == 1
    assert c.act(make_obs(phase=3, elapsed=10)) == 0


def test_queue_aware_picks_longest_queue(info, make_obs):
    c = QueueAwareController()
    c.reset(info)
    h = np.zeros(12)
    h[lane_index(info, "E2C_0")] = 10
    h[lane_index(info, "W2C_1")] = 8
    assert c.act(make_obs(phase=0, halting=h, counts=h)) == 2
    assert c.act(make_obs(phase=0, halting=np.zeros(12), counts=np.zeros(12))) == 0  # tie keeps phase


def test_max_pressure_uses_downstream(info, make_obs):
    c = MaxPressureController()
    c.reset(info)
    counts = np.zeros(12)
    counts[lane_index(info, "N2C_2")] = 15
    counts[lane_index(info, "S2C_2")] = 15
    assert c.act(make_obs(phase=0, counts=counts, out=np.zeros(12))) == 1
    # blocked downstream lanes remove the pressure of the left-turn phase
    out = np.zeros(12)
    out[info.out_lanes.index("C2E_2")] = 40
    out[info.out_lanes.index("C2W_2")] = 40
    assert c.phase_pressures(make_obs(counts=counts, out=out))[1] < 0


def test_max_red_serves_starved_phase():
    s = SafetyLayer(GREENS, 3, 1, 10, 60, max_red=120)
    for t in range(0, 130, 5):
        s.served(0, t)
    s.served(2, 50)
    d = s.resolve(current=0, elapsed=20, requested=0, now=130)
    assert d.action == 1 and d.override == "max_red"   # phase 1 never served, phase 3 too: lowest index first
    assert s.resolve(current=0, elapsed=5, requested=0, now=130).action == 0  # min green still respected
