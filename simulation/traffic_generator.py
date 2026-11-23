"""Generate SUMO route files for the traffic scenarios defined in configs/default.json.

Each scenario is a list of time segments. In every segment each approach (N, S, E, W) has a
demand in vehicles/hour. Every simulated second a vehicle is inserted on an approach with
probability flow/3600 (a Bernoulli approximation of Poisson arrivals); its movement
(left/straight/right) is drawn from the turning ratios. A seed makes every file reproducible.

Usage (writes sumo/routes.rou.xml for SUMO-GUI):
    python -m simulation.traffic_generator --scenario normal --seed 42
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

APPROACHES = ("N", "S", "E", "W")
STRAIGHT = {"N": "S", "S": "N", "E": "W", "W": "E"}
RIGHT = {"N": "W", "S": "E", "E": "N", "W": "S"}
LEFT = {"N": "E", "S": "W", "E": "S", "W": "N"}
MOVES = {"left": LEFT, "straight": STRAIGHT, "right": RIGHT}


def route_edges(approach: str, move: str) -> str:
    return f"{approach}2C C2{MOVES[move][approach]}"


def build_vehicles(scenario: dict, turning_default: dict, seed: int, horizon: int):
    """Return a list of (depart, approach, move) tuples, sorted by departure time."""
    rng = random.Random(seed)
    turning = scenario.get("turning", turning_default)
    moves = list(turning.keys())
    weights = [turning[m] for m in moves]
    segments = scenario["segments"]

    vehicles = []
    for t in range(horizon):
        frac = t / horizon
        seg = next((s for s in segments if frac < s["end_frac"]), segments[-1])
        for a in APPROACHES:
            if rng.random() < seg["flows"].get(a, 0) / 3600.0:
                vehicles.append((t, a, rng.choices(moves, weights)[0]))
    return vehicles


def write_route_file(vehicles, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>',
    ]
    for a in APPROACHES:
        for m in MOVES:
            lines.append(f'    <route id="{a}_{m}" edges="{route_edges(a, m)}"/>')
    for i, (t, a, m) in enumerate(vehicles):
        lines.append(
            f'    <vehicle id="v{i}_{a}_{m}" type="car" route="{a}_{m}" depart="{t}" '
            f'departLane="best" departSpeed="max"/>'
        )
    lines.append("</routes>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def generate_routes(cfg: dict, scenario_name: str, seed: int, path: str | Path, horizon: int | None = None) -> Path:
    """Write the route file for one scenario (fault scenarios use their base demand)."""
    horizon = horizon or cfg["simulation"]["horizon"]
    if scenario_name.startswith("fault_"):
        scenario_name = cfg["faults"]["base_scenario"]
    scenario = cfg["scenarios"][scenario_name]
    vehicles = build_vehicles(scenario, cfg["traffic"]["turning"], seed, horizon)
    return write_route_file(vehicles, path)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from simulation.config import load_config
    from simulation.sumo_utils import SUMO_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="normal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(SUMO_DIR / "routes.rou.xml"))
    args = parser.parse_args()
    out = generate_routes(load_config(), args.scenario, args.seed, args.out)
    print(f"Wrote {out}")
