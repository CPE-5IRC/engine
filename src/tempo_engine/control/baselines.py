"""Reference controllers. They read the same sensors as the learned ones."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .city import CityMap, Controller, Reading, downstream, gather, obey


def _next_phase(city: CityMap, phase: Tensor) -> Tensor:
    return (phase + 1) % city.phase_mask.sum(-1).clamp(min=1)


def _of_phase(table: Tensor, phase: Tensor) -> Tensor:
    """Row of ``table[J, P, ...]`` for the phase of every junction, ``[B, J, ...]``."""
    return table[torch.arange(table.shape[0], device=table.device), phase]


def _resting(city: CityMap) -> Tensor:
    """Phases of junctions with signals where every light is red, ``[J, P]``."""
    return city.phase_mask & (city.serves_lane.sum(-1) + city.serves_walk.sum(-1) == 0)


@dataclass(frozen=True)
class Actuated(Controller):
    """Extends the green while vehicles keep coming, then goes to the next phase with demand.

    ``rest`` puts every light to red when nobody comes, at the junctions that have such a phase.
    """

    gap: float = 3.0  # s
    max_green: float = 45.0  # s
    rest: bool = False

    def act(self, city: CityMap, reading: Reading) -> Tensor:
        lane_served, walk_served = city.serves_lane > 0, city.serves_walk > 0
        vehicles = gather(reading.stopped + reading.moving, city.lanes)
        demand = torch.einsum("bja,jpa->bjp", vehicles, lane_served.float())
        demand += torch.einsum("bjw,jpw->bjp", gather(reading.walkers, city.walks), walk_served.float())

        arrival = reading.next_arrival[:, city.lanes.clamp(min=0)]
        coming = (arrival < self.gap) | (gather(reading.stopped, city.lanes) > 0)
        busy = (coming & (city.lanes >= 0) & _of_phase(lane_served, reading.phase)).any(-1)
        over = ~busy | (reading.phase_time >= self.max_green)

        # First following phase with demand. Without any, stay.
        wish, found = reading.phase, torch.zeros_like(reading.changing)
        candidate = reading.phase
        for _ in range(city.phase_mask.shape[1] - 1):
            candidate = _next_phase(city, candidate)
            take = ~found & (demand.gather(-1, candidate.unsqueeze(-1)).squeeze(-1) > 0)
            wish, found = torch.where(take, candidate, wish), found | take
        if self.rest:
            resting = _resting(city)
            wish = torch.where(resting.any(-1) & ~found, resting.long().argmax(-1), wish)
            over = over & ~_of_phase(resting, reading.phase)  # the local controller wakes the junction up
        return obey(torch.where(over, wish, reading.phase), reading)


@dataclass(frozen=True)
class MaxPressure(Controller):
    """Serves the phase with the largest difference between queues before and after the junction."""

    walker_weight: float = 0.5
    switch_margin: float = 2.0  # advantage needed to give up the current green

    def act(self, city: CityMap, reading: Reading) -> Tensor:
        queue = reading.stopped + reading.moving
        pressure = torch.einsum("bja,jpa->bjp", gather(queue, city.lanes) - downstream(queue, city), city.serves_lane)
        walkers = gather(reading.walkers, city.walks)
        pressure = pressure + self.walker_weight * torch.einsum("bjw,jpw->bjp", walkers, city.serves_walk)
        pressure = pressure.scatter_add(
            -1, reading.phase.unsqueeze(-1), torch.full_like(pressure[..., :1], self.switch_margin)
        )
        return pressure.masked_fill(~reading.allowed | _resting(city), -torch.inf).argmax(-1)
