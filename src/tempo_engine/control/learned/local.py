"""Level 1. A junction decides alone, from what its sensors see now.

Each approach lane and crosswalk is encoded alone. A phase is described by the sum of what it serves
and of what it leaves waiting, then gets one score. Nothing depends on the number of lanes or phases,
so every junction shares the same weights.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn

from ..city import CityMap
from .observer import LANE_FEATURES, PHASE_FEATURES, WALK_FEATURES, Features


def mlp(inputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden))


class LocalPolicy(nn.Module):
    memory: ClassVar[int] = 0  # decisions to remember

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.hidden = hidden
        self.lane = mlp(LANE_FEATURES, hidden)
        self.walk = mlp(WALK_FEATURES, hidden)
        self.phase = nn.Sequential(nn.Linear(2 * hidden + PHASE_FEATURES, hidden), nn.ReLU())
        self.score = nn.Linear(2 * hidden, 1)
        nn.init.orthogonal_(self.score.weight, 0.01)

    def encode(self, city: CityMap, x: Features) -> tuple[Tensor, Tensor | None]:
        """Code of every approach ``[B, N, H]``, and the arrivals it forecasts if the level does."""
        return self.lane(self.look(x)), None

    def look(self, x: Features) -> Tensor:
        """What is known of every approach, ``[B, N, ...]``."""
        return x.lanes

    def describe(self, city: CityMap, x: Features) -> Tensor:
        """What is known of the phases of the junctions with signals, ``[B, S, P, ...]``."""
        return x.phases[:, city.signals]

    def forward(self, city: CityMap, x: Features) -> tuple[Tensor, Tensor | None]:
        """Logits ``[B, J, P]``, minus infinity for the phases the local controller would refuse, and forecast."""
        code, forecast = self.encode(city, x)
        s, at = city.signals, city.signal_lanes
        lanes = code[:, at.clamp(min=0)] * (at >= 0).unsqueeze(-1)
        walks = self.walk(x.walks[:, s]) * (city.walks[s] >= 0).unsqueeze(-1)
        served = torch.einsum("bsah,spa->bsph", lanes, city.serves_lane[s])
        served = served + torch.einsum("bswh,spw->bsph", walks, city.serves_walk[s])
        left = (lanes.sum(-2) + walks.sum(-2)).unsqueeze(-2) - served
        h = self.phase(torch.cat([served, left, self.describe(city, x)], -1)) * city.phase_mask[s].unsqueeze(-1)
        rivals = h.sum(-2, keepdim=True) - h
        score = self.score(torch.cat([h, rivals], -1)).squeeze(-1)
        logits = torch.zeros_like(x.phases[..., 0]).index_copy(1, s, score)
        return logits.masked_fill(~x.allowed, -torch.inf), forecast
