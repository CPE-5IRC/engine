"""What a controller knows about a city: a static map and the latest reading of the sensors.

Everything is a padded tensor. Junctions of different shapes share the same tables, with masks.
Letters used in shapes: B cities, J junctions, P phases, A approach lanes, W crosswalks, L lanes.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from typing import Protocol

import torch
from torch import Tensor


@dataclass(frozen=True)
class CityMap:
    """Static description. Index -1 means padding."""

    lanes: Tensor  # [J, A] approach lanes of each junction
    walks: Tensor  # [J, W] crosswalks of each junction
    after: Tensor  # [J, A, D] lanes reached from each approach lane
    serves_lane: Tensor  # [J, P, A] share of the movements of a lane that are green in a phase
    serves_walk: Tensor  # [J, P, W]
    phase_mask: Tensor  # [J, P]
    neighbours: Tensor  # [K, 2] junction pairs (from, to)

    def to(self, device: torch.device | str) -> CityMap:
        return CityMap(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    # Learned controllers skip the padding: they work on the list of the N approach lanes of the city.

    @cached_property
    def approaches(self) -> tuple[Tensor, Tensor, Tensor]:
        """Lane, junction and slot in ``lanes`` of every approach, ``[N]`` each."""
        junction, slot = (self.lanes >= 0).nonzero(as_tuple=True)
        return self.lanes[junction, slot], junction, slot

    @cached_property
    def signals(self) -> Tensor:
        """Junctions with a choice between phases, ``[S]``."""
        return (self.phase_mask.sum(-1) > 1).nonzero().squeeze(-1)

    @cached_property
    def adjacency(self) -> Tensor:
        """Mean over the next junctions, in both directions, ``[J, J]``."""
        near = torch.zeros(len(self.phase_mask), len(self.phase_mask), device=self.phase_mask.device)
        a, b = self.neighbours.T
        near[a, b] = near[b, a] = 1.0
        return near / near.sum(1, keepdim=True).clamp(min=1)

    @cached_property
    def signal_lanes(self) -> Tensor:
        """Position in ``approaches`` of the lanes of each junction with signals, ``[S, A]``, or -1."""
        _, junction, slot = self.approaches
        where = torch.full_like(self.lanes, -1)
        where[junction, slot] = torch.arange(len(junction), device=where.device)
        return where[self.signals]

    @cached_property
    def links(self) -> tuple[Tensor, Tensor]:
        """Approaches (from, to) that follow each other across a junction, with signals or not, ``[E]`` each."""
        lane, junction, slot = self.approaches
        after = self.after[junction, slot]
        where = torch.full((int(max(self.lanes.max(), self.after.max())) + 1,), -1, device=lane.device)
        where[lane] = torch.arange(len(lane), device=lane.device)
        to = torch.where(after >= 0, where[after.clamp(min=0)], -1)
        start, k = (to >= 0).nonzero(as_tuple=True)
        return start, to[start, k]


@dataclass(frozen=True)
class Reading:
    """Latest sensor values and signal states, first axis B."""

    stopped: Tensor  # [B, L]
    moving: Tensor  # [B, L]
    next_arrival: Tensor  # [B, L] seconds, large when nobody comes
    fastest: Tensor  # [B, L] highest speed in the camera zone, m/s
    passages: Tensor  # [B, L, loops] vehicles counted since the city started, from the stop line upwards
    age: Tensor  # [B, L] seconds since a failed sensor last answered
    walkers: Tensor  # [B, crosswalks]
    walk_wait: Tensor  # [B, crosswalks] longest wait, s
    phase: Tensor  # [B, J]
    phase_time: Tensor  # [B, J] seconds of green
    changing: Tensor  # [B, J] bool
    allowed: Tensor  # [B, J, P] bool, orders the local controller accepts now


class Controller(Protocol):
    """Every controller, local or communicating, sees the whole city and returns one phase per junction."""

    decision: float | None = None  # s between two orders, chosen by the scenario when None

    def reset(self) -> None:
        """Forgets the past, before another city."""

    def act(self, city: CityMap, reading: Reading) -> Tensor: ...


def gather(values: Tensor, index: Tensor) -> Tensor:
    """``values[:, index]`` with 0 where ``index`` is -1. ``[B, N]`` and ``[...]`` give ``[B, ...]``."""
    return values[:, index.clamp(min=0)] * (index >= 0)


def downstream(values: Tensor, city: CityMap) -> Tensor:
    """Mean of a lane value over the lanes reached from each approach lane, ``[B, J, A]``."""
    return gather(values, city.after).sum(-1) / (city.after >= 0).sum(-1).clamp(min=1)


def obey(wish: Tensor, reading: Reading) -> Tensor:
    """Keeps the current phase when the wish would be refused."""
    ok = reading.allowed.gather(-1, wish.unsqueeze(-1)).squeeze(-1)
    return torch.where(ok, wish, reading.phase)
