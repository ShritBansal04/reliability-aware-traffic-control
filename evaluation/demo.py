"""Watch any controller run in SUMO-GUI (for demos and screenshots).

    python -m evaluation.demo --controller max_pressure --scenario heavy
    python -m evaluation.demo --controller hybrid --scenario fault_missing --model models/dqn/best.pt

The terminal prints every decision: time, green phase, queue and (for the hybrid controller)
the active mode and reliability reasons. Use the "Delay" box in the SUMO-GUI toolbar to
slow down or speed up the animation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers import CONTROLLERS, make_controller  # noqa: E402
from evaluation.metrics import run_episode  # noqa: E402
from simulation.config import load_config  # noqa: E402
from simulation.sumo_utils import PROJECT_ROOT  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--controller", default="max_pressure", choices=CONTROLLERS)
    p.add_argument("--scenario", default="normal")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=1800, help="simulated seconds")
    p.add_argument("--model", default=None, help="DQN checkpoint for dqn/hybrid")
    a = p.parse_args()

    cfg = load_config()
    ctrl = make_controller(a.controller, cfg, a.model)

    def show(row):
        extra = f" | {row['mode']:12s} {row['reliability']:10s} {row['reasons']}" if "mode" in row else ""
        fault = " | FAULT ACTIVE" if row["fault_active"] else ""
        print(f"t={row['time']:6.0f}s  phase {row['action']}  queue {row['mean_queue']:5.1f}{extra}{fault}", flush=True)

    summary, _, events = run_episode(cfg, ctrl, a.scenario, a.seed, PROJECT_ROOT / "results" / "demo",
                                     horizon=a.horizon, gui=True, callback=show)
    print("\nSummary:")
    for k in ("avg_waiting_time", "avg_queue", "throughput", "avg_travel_time", "phase_switches",
              "controller_switches", "fallback_duration"):
        if k in summary:
            print(f"  {k}: {summary[k]}")
    for e in events:
        print(f"  switch at {e['time']:.0f}s: {e['from']} -> {e['to']} ({e['reasons']})")


if __name__ == "__main__":
    main()
