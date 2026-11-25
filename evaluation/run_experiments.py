"""Run the comparison experiments: controllers x scenarios x seeds.

    python -m evaluation.run_experiments                      # everything in configs -> experiments
    python -m evaluation.run_experiments --controllers fixed_time max_pressure --scenarios normal --seeds 2000
    python -m evaluation.run_experiments --quick              # 1 seed, 900 s, to check the pipeline

Every controller sees identical route files (same scenario + seed), simulation length and
fault windows. Results go to results/<run name>/:
    summary.csv           one row per run with every metric
    timelines/*.csv       per-decision log (queue, phase, mode, reliability, fault ground truth)
    events.csv            hybrid controller mode changes with reasons
    config.json           the exact configuration used
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers import make_controller  # noqa: E402
from evaluation.metrics import run_episode  # noqa: E402
from simulation.config import load_config, save_config  # noqa: E402
from simulation.sumo_utils import PROJECT_ROOT  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--controllers", nargs="+", default=None)
    p.add_argument("--scenarios", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--model", default=None, help="DQN checkpoint (default: configs -> experiments.model)")
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--name", default=None, help="results folder name (default: timestamp)")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--resume", action="store_true", help="skip runs already in <run>/summary.csv")
    p.add_argument("--max-seconds", type=float, default=None, help="stop cleanly after about this long")
    args = p.parse_args()

    cfg = load_config(args.config)
    ex = cfg["experiments"]
    controllers = args.controllers or ex["controllers"]
    scenarios = args.scenarios or ex["scenarios"]
    seeds = args.seeds or ex["seeds"]
    horizon = args.horizon or cfg["simulation"]["horizon"]
    if args.quick:
        seeds, horizon = seeds[:1], 900
    model = Path(args.model or PROJECT_ROOT / ex["model"])
    if not model.exists() and {"dqn", "hybrid"} & set(controllers):
        print(f"WARNING: no DQN model at {model} - skipping dqn and hybrid. Train first with `python -m rl.train`.")
        controllers = [c for c in controllers if c not in ("dqn", "hybrid")]

    out = PROJECT_ROOT / "results" / (args.name or time.strftime("exp_%Y%m%d_%H%M%S"))
    (out / "timelines").mkdir(parents=True, exist_ok=True)
    cfg["simulation"]["horizon"] = horizon
    cfg["experiments"].update({"controllers": controllers, "scenarios": scenarios, "seeds": seeds,
                               "model": str(model)})
    if not (args.resume and (out / "config.json").exists()):
        save_config(cfg, out / "config.json")

    summaries, events, done = [], [], set()
    if args.resume and (out / "summary.csv").exists():
        prev = pd.read_csv(out / "summary.csv")
        summaries = prev.to_dict("records")
        done = {(r["controller"], r["scenario"], int(r["seed"])) for r in summaries}
        if (out / "events.csv").exists() and (out / "events.csv").stat().st_size > 2:
            events = pd.read_csv(out / "events.csv").to_dict("records")
    t_start, run_est = time.time(), 30.0
    total, k = len(controllers) * len(scenarios) * len(seeds), 0
    for scenario in scenarios:
        for seed in seeds:
            for name in controllers:
                k += 1
                if (name, scenario, seed) in done:
                    continue
                if args.max_seconds and time.time() - t_start + run_est * 1.3 > args.max_seconds:
                    print(f"PAUSED with {len(done)}/{total} runs done", flush=True)
                    sys.exit(3)
                t0 = time.time()
                ctrl = make_controller(name, cfg, str(model))
                summary, timeline, ev = run_episode(cfg, ctrl, scenario, seed, out, horizon=horizon)
                timeline.to_csv(out / "timelines" / f"{name}_{scenario}_{seed}.csv", index=False)
                summaries.append(summary)
                events += ev
                pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
                pd.DataFrame(events).to_csv(out / "events.csv", index=False)
                done.add((name, scenario, seed))
                run_est = max(run_est * 0.7, time.time() - t0)
                print(f"[{k}/{total}] {name:12s} {scenario:14s} seed {seed}: "
                      f"wait {summary.get('avg_waiting_time', float('nan')):6.1f}s  "
                      f"queue {summary['avg_queue']:5.1f}  thr {summary['throughput']:5d}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
    print("ALL RUNS COMPLETE")
    print(f"\nDone. Results in {out}\nNext: python -m evaluation.plots {out}")


if __name__ == "__main__":
    main()
