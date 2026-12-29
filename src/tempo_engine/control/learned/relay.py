"""The learned policy while traffic flows, the planner once it gets dense.

The policy changes the lights often, which shortens every wait. In dense traffic each change wastes green, and
the planner, which prices the next 90 s, does better. The city measures its own traffic at its entries.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..city import CityMap, Controller, Reading
from ..planner import PlanMap, Planner, best
from .controller import PolicyController
from .local import LocalPolicy


class Relay(Controller):
    def __init__(self, policy: LocalPolicy, streets: PlanMap, dense: float = 0.75, margin: float = 0.05) -> None:
        """``dense`` is the traffic at the entries, 1 for the reference demand, above which the planner decides."""
        self.learned, self.planner = PolicyController(policy, streets), Planner(streets)
        self.decision, self.dense, self.margin = self.planner.decision, dense, margin
        self.reset()

    def reset(self) -> None:
        self.learned.reset()
        self.planner.reset()
        self._planned: Tensor | None = None

    @torch.no_grad()
    def act(self, city: CityMap, reading: Reading) -> Tensor:
        options = self.planner.propose(city, reading)
        planned = self._dense()
        asked, signals = options.asked(city, reading), city.signals
        wanted = self.learned.act(city, reading)[:, signals]
        cost = -options.handicap(self.planner.config)
        choice = torch.where(planned, cost.argmax(-1), best(cost, asked, wanted))
        orders = self.planner.commit(city, reading, options, choice)
        # No schedule may ask for the phase the policy wants: its order wins, the forecast is only approximate.
        orders[:, signals] = torch.where(planned, orders[:, signals], wanted)
        return orders

    def _dense(self) -> Tensor:
        """Cities ruled by the planner now ``[B, 1]``. The margin avoids going back and forth."""
        traffic = self.planner.traffic
        before = torch.zeros_like(traffic, dtype=torch.bool) if self._planned is None else self._planned
        self._planned = traffic > torch.where(before, self.dense - self.margin, self.dense + self.margin)
        return self._planned
