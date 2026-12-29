"""Level 3. Junctions also exchange learned messages with their neighbours, before they forecast and decide.

A message follows the streets both ways: upstream junctions announce what they send, downstream ones
say how much room is left. Each round reaches one junction further.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn

from ..city import CityMap
from .local import mlp
from .predictive import PredictivePolicy


class Exchange(nn.Module):
    """One round of messages between approaches that follow each other."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.upstream, self.downstream = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.update = mlp(3 * hidden, hidden)
        nn.init.zeros_(self.update[-1].weight)  # silent at first: the level starts as the previous one
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, city: CityMap, code: Tensor) -> Tensor:
        start, end = city.links
        none = torch.zeros_like(code)
        above = none.index_add(1, end, self.upstream(code)[:, start])
        below = none.index_add(1, start, self.downstream(code)[:, end])
        return code + self.update(torch.cat([code, above, below], -1).relu())


class CommunicatingPolicy(PredictivePolicy):
    rounds: ClassVar[int] = 2

    def __init__(self, hidden: int = 64) -> None:
        super().__init__(hidden)
        self.exchanges = nn.ModuleList(Exchange(hidden) for _ in range(self.rounds))

    def share(self, city: CityMap, code: Tensor) -> Tensor:
        for exchange in self.exchanges:
            code = exchange(city, code)
        return code
