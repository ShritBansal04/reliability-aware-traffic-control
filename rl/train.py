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


def train(cfg: dict, out: Path, episodes: int, horizon: int) -> None:
    tr, sim = cfg["training"], cfg["simulation"]
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.json")
    rng = np.random.default_rng(tr["seed"])
    est_steps = episodes * horizon // (sim["decision_interval"] + 1)

    agent, op_range, best = None, None, np.inf
    log, val_log = [], []
    for ep in range(episodes):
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
        row = {"episode": ep, "scenario": scenario, "seed": seed, "decisions": n,
               "total_reward": ep_reward, "mean_reward": ep_reward / max(n, 1),
               "epsilon": agent.epsilon, "mean_loss": float(np.mean(losses)) if losses else np.nan,
               "avg_waiting_time": summary.get("avg_waiting_time"), "avg_queue": summary["avg_queue"],
               "throughput": summary["throughput"], "seconds": round(time.time() - t0, 1)}
        log.append(row)
        print(f"ep {ep:4d} {scenario:8s} reward {ep_reward:9.1f} eps {agent.epsilon:.3f} "
              f"wait {row['avg_waiting_time'] or float('nan'):7.1f}s queue {row['avg_queue']:6.1f} "
              f"loss {row['mean_loss']:.4f} ({row['seconds']}s)", flush=True)
        pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)

        extra = {"operating_range": op_range.to_dict(), "episode": ep, "reward_cfg": cfg["reward"]}
        agent.save(out / "last.pt", extra)
        if (ep + 1) % tr["val_every"] == 0 or ep == episodes - 1:
            score = validate(cfg, agent, out, horizon)
            val_log.append({"episode": ep, "val_avg_waiting_time": score})
            pd.DataFrame(val_log).to_csv(out / "validation_log.csv", index=False)
            print(f"   validation avg waiting time {score:.1f}s (best {best:.1f}s)", flush=True)
            if score < best:
                best = score
                agent.save(out / "best.pt", {**extra, "val_avg_waiting_time": score})
                print("   saved new best model", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--out", default=str(PROJECT_ROOT / "models" / "dqn"))
    p.add_argument("--debug", action="store_true", help="3 episodes of 300 s, validation each episode")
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
    train(cfg, out, episodes, horizon)
