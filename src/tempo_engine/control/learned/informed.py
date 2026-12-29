"""Level 4. The junction also knows its city: its streets, their usual traffic and the coordinated plan.

Sensors say how many vehicles wait, not how many still fit in the street. The plan says when the platoons of
the neighbours are expected. The policy is free to follow this plan or not: it only sees what it asks for.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..city import CityMap
from .communicating import CommunicatingPolicy
from .local import mlp
from .observer import FLOWS, LANE_FEATURES, PHASE_FEATURES, PLACE_FEATURES, PLAN_FEATURES, Features


class InformedPolicy(CommunicatingPolicy):
    def __init__(self, hidden: int = 64) -> None:
        super().__init__(hidden)
        self.lane = mlp(LANE_FEATURES + self.memory * FLOWS + 1 + PLACE_FEATURES, hidden)
        self.phase = nn.Sequential(nn.Linear(2 * hidden + PHASE_FEATURES + PLAN_FEATURES, hidden), nn.ReLU())

    def look(self, x: Features) -> Tensor:
        return torch.cat([super().look(x), x.place], -1)

    def describe(self, city: CityMap, x: Features) -> Tensor:
        return torch.cat([super().describe(city, x), x.plan], -1)
