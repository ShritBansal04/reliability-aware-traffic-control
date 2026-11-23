"""Q-network: a small multilayer perceptron mapping the lane-based state to one Q-value per green phase."""
from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: list[int] = (128, 128)):
        super().__init__()
        layers, prev = [], state_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
