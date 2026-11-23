"""Shared fixtures: a synthetic intersection that mirrors the SUMO layout, so the logic can be
tested without SUMO. Approaches N, E, S, W each have 4 signal links:
lane 0 -> right, lane 0 -> straight, lane 1 -> straight, lane 2 -> left."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.config import load_config  # noqa: E402
from simulation.state_collector import IntersectionInfo, Observation  # noqa: E402

GREENS = [
    "GGGgrrrrGGGgrrrr",  # 0: N-S through (+ permissive left)
    "rrrGrrrrrrrGrrrr",  # 1: N-S protected left
    "rrrrGGGgrrrrGGGg",  # 2: E-W through
    "rrrrrrrGrrrrrrrG",  # 3: E-W protected left
]
RIGHT = {"N": "W", "S": "E", "E": "N", "W": "S"}
STRAIGHT = {"N": "S", "S": "N", "E": "W", "W": "E"}
LEFT = {"N": "E", "S": "W", "E": "S", "W": "N"}


def make_links():
    links = []
    for a in "NESW":
        links.append([(f"{a}2C_0", f"C2{RIGHT[a]}_0", "")])
        links.append([(f"{a}2C_0", f"C2{STRAIGHT[a]}_0", "")])
        links.append([(f"{a}2C_1", f"C2{STRAIGHT[a]}_1", "")])
        links.append([(f"{a}2C_2", f"C2{LEFT[a]}_2", "")])
    return links


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def info():
    return IntersectionInfo.from_links(GREENS, [31, 10, 31, 10], make_links(), lambda lane: 300.0, 7.5, 13.89)


def lane_index(info, lane):
    return info.in_lanes.index(lane)


@pytest.fixture
def make_obs(info):
    def _make(t=100.0, phase=0, elapsed=20.0, counts=None, halting=None, out=None, measured_at=None):
        n_in, n_out = len(info.in_lanes), len(info.out_lanes)
        c = np.full(n_in, 3.0) if counts is None else np.asarray(counts, float)
        h = np.full(n_in, 1.0) if halting is None else np.asarray(halting, float)
        o = np.full(n_out, 2.0) if out is None else np.asarray(out, float)
        sp = np.full(n_in, 8.0)
        return Observation(t, t if measured_at is None else measured_at, c, h, sp, o, phase, elapsed)
    return _make
