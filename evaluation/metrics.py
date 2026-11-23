"""Run one controller on one scenario/seed and compute every evaluation metric."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from reliability.fault_injection import FaultInjector
from simulation.traffic_generator import generate_routes


def run_episode(cfg: dict, controller, scenario: str, seed: int, out_dir: str | Path,
                horizon: int | None = None, gui: bool = False, callback=None):
    """Returns (summary dict, timeline DataFrame, events list)."""
    from simulation.environment import SumoEnvironment  # needs traci

    out_dir = Path(out_dir)
    horizon = int(horizon or cfg["simulation"]["horizon"])
    route = generate_routes(cfg, scenario, seed, out_dir / "routes" / f"{scenario}_{seed}.rou.xml", horizon)
    fault = None
    if scenario.startswith("fault_"):
        fault = FaultInjector.from_config(cfg, scenario[len("fault_"):], horizon, seed)
    tripinfo = out_dir / "tripinfo" / f"{controller.name}_{scenario}_{seed}.xml"

    env = SumoEnvironment(cfg, route, seed, gui=gui, horizon=horizon, fault_injector=fault, tripinfo_file=tripinfo)
    obs = env.reset()
    controller.reset(env.info)
    rows = []
    while not env.done:
        t = obs.time
        action = controller.act(obs)
        row = {"time": t, "requested": int(action), "fault_active": bool(fault and fault.active(t))}
        row.update(controller.status())
        obs, info = env.step(action)
        row.update({k: info[k] for k in ("action", "override", "switched", "duration", "mean_queue",
                                          "max_lane_queue", "throughput")})
        rows.append(row)
        if callback:
            callback(row)
    summary = env.close()
    timeline = pd.DataFrame(rows)
    summary.update({"controller": controller.name, "scenario": scenario, "seed": seed, "horizon": horizon})
    summary.update(reliability_metrics(timeline, fault))
    events = [dict(e, controller=controller.name, scenario=scenario, seed=seed)
              for e in getattr(controller, "events", [])]
    return summary, timeline, events


def reliability_metrics(tl: pd.DataFrame, fault: FaultInjector | None) -> dict:
    """Controller switching, fallback time and fault-detection quality (hybrid controller only)."""
    if tl.empty or "mode" not in tl:
        return {}
    out = {
        "controller_switches": int((tl["mode"] != tl["mode"].shift()).iloc[1:].sum()),
        "fallback_duration": float(tl.loc[tl["mode"] != "DQN", "duration"].sum()),
        "fixed_time_duration": float(tl.loc[tl["mode"] == "FIXED_TIME", "duration"].sum()),
    }
    alarm, active = tl["sensor_alarm"].astype(bool), tl["fault_active"].astype(bool)
    tp, fn = int((alarm & active).sum()), int((~alarm & active).sum())
    fp, tn = int((alarm & ~active).sum()), int((~alarm & ~active).sum())
    out.update({
        "false_alarms": fp,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else np.nan,
        "ood_alarms": int(tl["reasons"].str.contains("OUT_OF_RANGE", na=False).sum()),
    })
    if fault is not None and fault.mode != "none":
        out["detection_rate"] = tp / (tp + fn) if tp + fn else np.nan
        out["missed_detections"] = fn
        hits = tl[alarm & (tl["time"] >= fault.start)]
        out["detection_delay"] = float(hits["time"].iloc[0] - fault.start) if len(hits) else np.nan
        after = tl[tl["time"] >= fault.end]
        back = after[after["mode"] == "DQN"]
        out["recovery_delay"] = float(back["time"].iloc[0] - fault.end) if len(back) else np.nan
    return out
