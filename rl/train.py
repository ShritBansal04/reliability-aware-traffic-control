"""Train the DQN controller.

    python -m rl.train --debug           # 3 short episodes to check everything runs
    python -m rl.train                   # full run (configs/default.json -> "training")
    python -m rl.train --episodes 200 --out models/dqn_long

Each episode uses a random training scenario and a fresh training seed. Every `val_every`
episodes the greedy policy is validated on separate validation seeds; the checkpoint with the
lowest mean validation waiting time is saved as best.pt. Evaluation seeds (configs ->
experiments.seeds) are never used here.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers.base import Controller  # noqa: E402
from evaluation.metrics import run_episode  # noqa: E402
from rl.dqn_agent import DQNAgent  # noqa: E402
from rl.features import OperatingRange, compute_reward, encode_state, state_dim  # noqa: E402
from simulation.config import load_config, save_config  # noqa: E402
from simulation.environment import SumoEnvironment  # noqa: E402
from simulation.sumo_utils import PROJECT_ROOT  # noqa: E402
from simulation.traffic_generator import generate_routes  # noqa: E402


class _GreedyAgentController(Controller):
    """Wraps the agent being trained so validation can reuse run_episode."""
    name = "dqn_val"

    def __init__(self, agent, max_green):
        self.agent, self.max_green = agent, max_green

    def act(self, obs):
        return self.agent.act(encode_state(obs, self.info, self.max_green), greedy=True)


def validate(cfg, agent, out_dir, horizon) -> float:
    tr = cfg["training"]
    ctrl = _GreedyAgentController(agent, cfg["simulation"]["max_green"])
    waits = []
    for sc in tr["val_scenarios"]:
        for seed in tr["val_seeds"]:
            summary, _, _ = run_episode(cfg, ctrl, sc, seed, out_dir / "val", horizon=horizon)
            waits.append(summary.get("avg_waiting_time", np.nan))
    return float(np.nanmean(waits))


def train(cfg: dict, out: Path, episodes: int, horizon: int, max_seconds: float | None = None,
          resume: bool = False) -> bool:
    """Train; returns True when finished. With max_seconds, pauses cleanly before the budget runs
    out and saves its full state (network, optimiser, replay buffer, RNGs, logs) so that
    `--resume` continues exactly where it stopped."""
    import torch

    tr, sim = cfg["training"], cfg["simulation"]
    out.mkdir(parents=True, exist_ok=True)
    # The resume state (incl. replay buffer) can be kept elsewhere, e.g. on a fast local disk.
    import os
    state_dir = Path(os.environ.get("TRAIN_STATE_DIR", out))
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / f"{out.name}_train_state.pt"
    t_start = time.time()

    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        agent, op_range, rng = st["agent"], st["op_range"], st["rng"]
        log, val_log, best, ep, pending_val = st["log"], st["val_log"], st["best"], st["ep"], st["pending_val"]
        ep_est, val_est = st["ep_est"], st["val_est"]
        torch.set_rng_state(st["torch_rng"])
        print(f"Resumed at episode {ep} (best validation {best:.1f}s)", flush=True)
    else:
        save_config(cfg, out / "config.json")
        rng = np.random.default_rng(tr["seed"])
        agent, op_range, best, ep, pending_val = None, None, np.inf, 0, False
        log, val_log, ep_est, val_est = [], [], 30.0, 90.0

    def save_state():
        torch.save({"agent": agent, "op_range": op_range, "rng": rng, "log": log, "val_log": val_log,
                    "best": best, "ep": ep, "pending_val": pending_val, "ep_est": ep_est, "val_est": val_est,
                    "torch_rng": torch.get_rng_state()}, str(state_path) + ".tmp")
        os.replace(str(state_path) + ".tmp", state_path)   # atomic: never leaves a half-written file

    worked = [False]   # always do at least one episode/validation per call

    def over_budget(need: float) -> bool:
        return worked[0] and max_seconds is not None and time.time() - t_start + need > max_seconds

    est_steps = episodes * horizon // (sim["decision_interval"] + 1)
    while ep < episodes or pending_val:
        extra = {"operating_range": op_range.to_dict() if op_range else None, "episode": ep - 1,
                 "reward_cfg": cfg["reward"]}
        if pending_val:
            if over_budget(val_est * 1.2):
                save_state()
                print(f"PAUSED before validation at episode {ep}", flush=True)
                return False
            t0 = time.time()
            score = validate(cfg, agent, out, horizon)
            val_est = time.time() - t0
            val_log.append({"episode": ep - 1, "val_avg_waiting_time": score})
            pd.DataFrame(val_log).to_csv(out / "validation_log.csv", index=False)
            print(f"   validation avg waiting time {score:.1f}s (best {best:.1f}s)", flush=True)
            if score < best:
                best = score
                agent.save(out / "best.pt", {**extra, "val_avg_waiting_time": score})
                print("   saved new best model", flush=True)
            pending_val = False
            worked[0] = True
            continue

        if over_budget(ep_est * 1.3):
            save_state()
            print(f"PAUSED at episode {ep}/{episodes}", flush=True)
            return False
        t0 = time.time()
        scenario = str(rng.choice(tr["train_scenarios"]))
        seed = tr["seed"] + ep
        route = generate_routes(cfg, scenario, seed, out / "routes" / "train.rou.xml", horizon)
        env = SumoEnvironment(cfg, route, seed, horizon=horizon, tripinfo_file=out / "tripinfo" / "train.xml")
        obs = env.reset()
        info = env.info
        if agent is None:
            agent = DQNAgent(state_dim(info.n_in, info.n_actions), info.n_actions, cfg["dqn"], est_steps, tr["seed"])
            op_range = OperatingRange(info.n_in)
        s = encode_state(obs, info, sim["max_green"])
        ep_reward, losses, n = 0.0, [], 0
        while not env.done:
            a = agent.act(s)
            obs, step = env.step(a)
            op_range.update(env.true_obs)
            r = compute_reward(step, cfg["reward"], info.n_in)
            s2 = encode_state(obs, info, sim["max_green"])
            agent.remember(s, step["action"], r, s2, env.done)  # store the phase actually applied
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
            s, ep_reward, n = s2, ep_reward + r, n + 1
        summary = env.close()
        secs = time.time() - t0
        ep_est = max(ep_est * 0.7, secs) if log else secs
        row = {"episode": ep, "scenario": scenario, "seed": seed, "decisions": n,
               "total_reward": ep_reward, "mean_reward": ep_reward / max(n, 1),
               "epsilon": agent.epsilon, "mean_loss": float(np.mean(losses)) if losses else np.nan,
               "avg_waiting_time": summary.get("avg_waiting_time"), "avg_queue": summary["avg_queue"],
               "throughput": summary["throughput"], "seconds": round(secs, 1)}
        log.append(row)
        worked[0] = True
        wait = row["avg_waiting_time"] if row["avg_waiting_time"] is not None else float("nan")
        print(f"ep {ep:4d} {scenario:8s} reward {ep_reward:9.1f} eps {agent.epsilon:.3f} "
              f"wait {wait:7.1f}s queue {row['avg_queue']:6.1f} loss {row['mean_loss']:.4f} ({row['seconds']}s)",
              flush=True)
        pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
        ep += 1
        extra["operating_range"], extra["episode"] = op_range.to_dict(), ep - 1
        agent.save(out / "last.pt", extra)
        if ep % tr["val_every"] == 0 or ep == episodes:
            pending_val = True
    save_state()
    print("TRAINING COMPLETE", flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--out", default=str(PROJECT_ROOT / "models" / "dqn"))
    p.add_argument("--debug", action="store_true", help="3 episodes of 300 s, validation each episode")
    p.add_argument("--resume", action="store_true", help="continue from <out>/train_state.pt")
    p.add_argument("--max-seconds", type=float, default=None, help="pause cleanly after about this long")
    args = p.parse_args()
    cfg = load_config(args.config)
    episodes = args.episodes or cfg["training"]["episodes"]
    horizon = args.horizon or cfg["training"]["episode_horizon"]
    out = Path(args.out)
    if args.debug:
        episodes, horizon = 3, 300
        cfg["training"]["val_every"], cfg["training"]["val_seeds"] = 1, [1000]
        cfg["dqn"]["learn_start"] = 64
        out = PROJECT_ROOT / "models" / "dqn_debug"
    done = train(cfg, out, episodes, horizon, args.max_seconds, args.resume)
    sys.exit(0 if done else 3)
