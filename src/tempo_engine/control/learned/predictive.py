"""Level 2. Same junction, same sensors, but it remembers the last minutes and forecasts who will arrive.

The forecast learns from the counts that follow, which the junction measures by itself. It corrects
the usual flow of the last ten minutes, so an untrained forecast is already that usual flow.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn

from ..city import CityMap
from .local import LocalPolicy, mlp
from .observer import FLOWS, LANE_FEATURES, Features

BINS = 4  # intervals of the forecast
BIN = 3  # decisions in one interval, 15 s


class PredictivePolicy(LocalPolicy):
    memory: ClassVar[int] = 24  # two minutes, longer than a cycle of the neighbours

    def __init__(self, hidden: int = 64) -> None:
        super().__init__(hidden)
        self.lane = mlp(LANE_FEATURES + self.memory * FLOWS + 1, hidden)
        self.correction = nn.Linear(hidden, BINS)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.merge = mlp(hidden + BINS, hidden)

    def share(self, city: CityMap, code: Tensor) -> Tensor:
        """What a junction learns from others. Nothing at this level."""
        return code

    def look(self, x: Features) -> Tensor:
        return torch.cat([x.lanes, x.history, x.trend.unsqueeze(-1)], -1)

    def encode(self, city: CityMap, x: Features) -> tuple[Tensor, Tensor]:
        code = self.share(city, self.lane(self.look(x)))
        forecast = usual(x.trend) * self.correction(code).clamp(-4, 4).exp()
        return self.merge(torch.cat([code, forecast.detach()], -1)), forecast


def usual(trend: Tensor) -> Tensor:
    """Forecast without any model: the flow of the last ten minutes goes on, ``[..., BINS]`` vehicles."""
    return (trend * BIN + 0.02).unsqueeze(-1).expand(*trend.shape, BINS)
