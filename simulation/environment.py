"""Reusable SUMO environment shared by every controller.

    env = SumoEnvironment(cfg, route_file, seed)
    obs = env.reset()
    while not env.done:
        obs, info = env.step(controller.act(obs))
    summary = env.close()

The environment starts SUMO, reads the junction layout, applies controller requests through
the safety layer, advances the simulation, records ground-truth metrics every second, and
optionally passes observations through a fault injector. Metrics are always computed from
true SUMO data, never from (possibly corrupted) observations.
"""
from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import traci

from simulation.safety_layer import SafetyLayer
from simulation.state_collector import IntersectionInfo, Observation, collect
from simulation.sumo_utils import NET_FILE, find_binary

_labels = itertools.count()


class SumoEnvironment:
    def __init__(self, cfg: dict, route_file: str | Path, seed: int, gui: bool = False,
                 horizon: int | None = None, fault_injector=None, tripinfo_file: str | Path | None = None):
        sim = cfg["simulation"]
        self.cfg = cfg
        self.route_file = str(route_file)
        self.seed = int(seed)
        self.gui = gui
        self.horizon = int(horizon or sim["horizon"])
        self.tls = sim["tls_id"]
        self.interval = int(sim["decision_interval"])
        self.fault_injector = fault_injector
        self.tripinfo_file = str(tripinfo_file) if tripinfo_file else None
        self.conn = None
        self.info: IntersectionInfo | None = None
        self.safety: SafetyLayer | None = None
        if not Path(NET_FILE).exists():
            raise FileNotFoundError(f"{NET_FILE} not found - run `python sumo/build_network.py` first")

    # ------------------------------------------------------------------ setup
    def _command(self) -> list[str]:
        sim = self.cfg["simulation"]
        cmd = [
            find_binary("sumo-gui" if self.gui else "sumo"),
            "-n", str(NET_FILE), "-r", self.route_file,
            "--seed", str(self.seed),
            "--step-length", "1",
            "--time-to-teleport", str(sim["time_to_teleport"]),
            "--waiting-time-memory", "10000",
            "--no-step-log", "true",
            "--duration-log.disable", "true",
            "--no-warnings", "true",
        ]
        if self.tripinfo_file:
            Path(self.tripinfo_file).parent.mkdir(parents=True, exist_ok=True)
            cmd += ["--tripinfo-output", self.tripinfo_file, "--tripinfo-output.write-unfinished", "true"]
        if self.gui:
            cmd += ["--start", "true", "--quit-on-end", "true", "--delay", "50"]
        return cmd

    def reset(self) -> Observation:
        if self.conn is not None:
            self.close()
        label = f"env{next(_labels)}"
        traci.start(self._command(), label=label)
        self.conn = traci.getConnection(label)
        self._read_layout()
        if self.fault_injector is not None:
            self.fault_injector.reset(self.info)

        self.phase, self.elapsed = 0, 0.0
        self.conn.trafficlight.setRedYellowGreenState(self.tls, self.info.green_states[0])
        self.n_switches = 0
        self.step_log: list[tuple] = []     # (time, total_queue, max_lane_queue, passed, arrived, teleports)
        self.decision_log: list[dict] = []
        self._prev_ids = set()
        self._sim_step()
        return self.observe()

    def _read_layout(self):
        sim = self.cfg["simulation"]
        logic = self.conn.trafficlight.getAllProgramLogics(self.tls)[0]
        greens, durations = [], []
        for p in logic.phases:
            s = p.state
            if "y" not in s.lower() and any(c in "Gg" for c in s):
                greens.append(s)
                durations.append(float(p.duration))
        if sim.get("protected_left_only", True):
            # Remove permissive ('g', yield-to-oncoming) greens: left turns only move on their protected
            # phase. Permissive lefts waiting inside the junction caused junction deadlocks whenever an
            # adaptive controller switched straight to the other axis (see README, design decisions).
            greens = [g.replace("g", "r") for g in greens]
        links = self.conn.trafficlight.getControlledLinks(self.tls)
        self.info = IntersectionInfo.from_links(
            greens, durations, links, self.conn.lane.getLength, sim["vehicle_space"], sim["speed_limit"])
        self.safety = SafetyLayer(greens, sim["yellow_time"], sim["all_red_time"], sim["min_green"], sim["max_green"],
                                  sim.get("max_red"))
        self.in_edges = sorted({l.rsplit("_", 1)[0] for l in self.info.in_lanes})

    # --------------------------------------------------------------- stepping
    def _sim_step(self):
        c = self.conn
        c.simulationStep()
        lane_q = [c.lane.getLastStepHaltingNumber(l) for l in self.info.in_lanes]
        ids = set()
        for e in self.in_edges:
            ids.update(c.edge.getLastStepVehicleIDs(e))
        passed = len(self._prev_ids - ids)   # vehicles that left the approaches (entered the junction)
        self._prev_ids = ids
        self.step_log.append((c.simulation.getTime(), float(sum(lane_q)), float(max(lane_q)), passed,
                              c.simulation.getArrivedNumber(), c.simulation.getStartingTeleportNumber()))

    def _set_state(self, state: str):
        assert self.safety.is_safe(state), f"Safety layer blocked unsafe state {state}"
        self.conn.trafficlight.setRedYellowGreenState(self.tls, state)

    def step(self, requested) -> tuple[Observation, dict]:
        decision = self.safety.resolve(self.phase, self.elapsed, requested, self.time)
        start = len(self.step_log)
        switched = decision.action != self.phase
        if switched:
            for state, duration in self.safety.transition(self.phase, decision.action):
                self._set_state(state)
                for _ in range(duration):
                    self._sim_step()
            self.phase, self.elapsed = decision.action, 0.0
            self.n_switches += 1
        self._set_state(self.info.green_states[self.phase])
        for _ in range(self.interval):
            self._sim_step()
            self.elapsed += 1
            self.safety.served(self.phase, self.time)
            if self.done:
                break

        chunk = self.step_log[start:]
        queues = np.array([r[1] for r in chunk])
        info = {
            "time": self.time,
            "requested": decision.requested,
            "action": decision.action,
            "override": decision.override,
            "switched": switched,
            "duration": len(chunk),
            "mean_queue": float(queues.mean()) if len(queues) else 0.0,
            "waiting_time": float(queues.sum()),          # vehicle-seconds spent halted in this interval
            "max_lane_queue": float(max((r[2] for r in chunk), default=0.0)),
            "throughput": int(sum(r[3] for r in chunk)),  # vehicles that entered the junction
            "lane_waiting": float(sum(self.conn.lane.getWaitingTime(l) for l in self.info.in_lanes)),
        }
        return self.observe(), info

    def observe(self) -> Observation:
        obs = collect(self.conn, self.info, self.phase, self.elapsed)
        self.true_obs = obs
        if self.fault_injector is not None:
            obs = self.fault_injector.apply(obs)
        return obs

    @property
    def time(self) -> float:
        return self.conn.simulation.getTime()

    @property
    def done(self) -> bool:
        return self.time >= self.horizon

    # ---------------------------------------------------------------- results
    def close(self) -> dict:
        if self.conn is None:
            return {}
        remaining = self.conn.simulation.getMinExpectedNumber()
        self.conn.close()
        self.conn = None
        return self.summary(remaining)

    def summary(self, remaining: int = 0) -> dict:
        log = np.array(self.step_log, dtype=float) if self.step_log else np.zeros((1, 6))
        out = {
            "sim_time": float(log[-1, 0]),
            "avg_queue": float(log[:, 1].mean()),
            "max_total_queue": float(log[:, 1].max()),
            "max_lane_queue": float(log[:, 2].max()),
            "throughput": int(log[:, 4].sum()),           # vehicles that completed their route
            "junction_throughput": int(log[:, 3].sum()),  # vehicles that crossed the stop line
            "teleports": int(log[:, 5].sum()),
            "phase_switches": self.n_switches,
            "vehicles_remaining": int(remaining),
        }
        out.update(self._tripinfo_metrics())
        return out

    def _tripinfo_metrics(self) -> dict:
        if not self.tripinfo_file or not Path(self.tripinfo_file).exists():
            return {}
        waits, durations, losses, completed = [], [], [], 0
        for _, el in ET.iterparse(self.tripinfo_file):
            if el.tag == "tripinfo":
                waits.append(float(el.get("waitingTime", 0)))
                losses.append(float(el.get("timeLoss", 0)))
                if float(el.get("arrival", -1)) >= 0:
                    completed += 1
                    durations.append(float(el.get("duration", 0)))
                el.clear()
        if not waits:
            return {}
        return {
            "avg_waiting_time": float(np.mean(waits)),     # all departed vehicles, incl. unfinished
            "total_waiting_time": float(np.sum(waits)),
            "avg_time_loss": float(np.mean(losses)),
            "avg_travel_time": float(np.mean(durations)) if durations else float("nan"),
            "vehicles_departed": len(waits),
            "vehicles_completed": completed,
        }
