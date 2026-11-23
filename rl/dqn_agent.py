"""DQN agent: Q-network + target network, experience replay, epsilon-greedy exploration,
(optional) Double-DQN targets, Huber loss and Adam. CPU-friendly."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rl.model import QNetwork
from rl.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int, cfg: dict, total_steps: int = 100_000, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.state_dim, self.n_actions, self.cfg = state_dim, n_actions, cfg
        self.q = QNetwork(state_dim, n_actions, cfg["hidden"])
        self.target = QNetwork(state_dim, n_actions, cfg["hidden"])
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])
        self.buffer = ReplayBuffer(cfg["buffer_size"], state_dim, seed)
        self.decay_steps = max(1, int(cfg["eps_decay_frac"] * total_steps))
        self.steps = 0      # environment steps seen
        self.updates = 0    # gradient updates done

    # ------------------------------------------------------------ acting
    @property
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / self.decay_steps)
        return c["eps_start"] + frac * (c["eps_end"] - c["eps_start"])

    def q_values(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))[0].numpy()

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(state)))

    # ----------------------------------------------------------- learning
    def remember(self, s, a, r, s2, done) -> None:
        self.buffer.add(s, a, r, s2, done)
        self.steps += 1

    def learn(self) -> float | None:
        c = self.cfg
        if len(self.buffer) < max(c["learn_start"], c["batch_size"]):
            return None
        s, a, r, s2, d = (torch.as_tensor(x) for x in self.buffer.sample(c["batch_size"]))
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if c["double_dqn"]:
                next_a = self.q(s2).argmax(1, keepdim=True)
                next_q = self.target(s2).gather(1, next_a).squeeze(1)
            else:
                next_q = self.target(s2).max(1).values
            target = r + c["gamma"] * (1.0 - d) * next_q   # Bellman target
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), c["grad_clip"])
        self.opt.step()
        self.updates += 1
        if self.updates % c["target_update"] == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    # ------------------------------------------------------- checkpoints
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.q.state_dict(), "state_dim": self.state_dim,
                    "n_actions": self.n_actions, "cfg": self.cfg, **(extra or {})}, path)

    @classmethod
    def load(cls, path: str | Path) -> tuple["DQNAgent", dict]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(ckpt["state_dim"], ckpt["n_actions"], ckpt["cfg"])
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.target.load_state_dict(ckpt["state_dict"])
        agent.q.eval()
        return agent, ckpt
