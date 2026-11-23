"""DQN controller: greedy policy of a trained DQN checkpoint (no learning during evaluation).

It uses observations exactly as received, so corrupted inputs reach the network unchanged
(NaN/inf are only replaced so the network can run). This is the "DQN-only" condition.
"""
from __future__ import annotations

from controllers.base import Controller
from rl.features import encode_state


class DQNController(Controller):
    name = "dqn"

    def __init__(self, checkpoint_path: str, max_green: float):
        from rl.dqn_agent import DQNAgent  # imported here so other controllers work without PyTorch

        self.agent, self.ckpt = DQNAgent.load(checkpoint_path)
        self.max_green = max_green
        self.operating_range = self.ckpt.get("operating_range")

    def reset(self, info):
        super().reset(info)
        expected = self.ckpt["state_dim"]
        if expected != 3 * info.n_in + info.n_actions + 1 or self.ckpt["n_actions"] != info.n_actions:
            raise ValueError("Checkpoint does not match this intersection (state/action size differ)")

    def act(self, obs) -> int:
        return self.agent.act(encode_state(obs, self.info, self.max_green), greedy=True)
