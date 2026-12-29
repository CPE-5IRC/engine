"""Plays signal plans prepared in advance, second by second.

A plan is played as orders and not as the fixed plan of the cabinet, so that it can bend to traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor

from .city import CityMap, Controller, Reading, gather, obey


@dataclass(frozen=True)
class Plan:
    """When each junction is told to go to each phase. The first axis is a set of plans, or of cities."""

    cycle: Tensor  # [K, J] s
    offset: Tensor  # [K, J] time already spent in the cycle when the clock starts, s
    start: Tensor  # [K, J, P] time of the order in the cycle, s. Zero for the first phase, infinite for padding

    def __getitem__(self, rows) -> Plan:
        return Plan(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    def to(self, device: torch.device | str) -> Plan:
        return Plan(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def phase(self, clock: Tensor | float) -> Tensor:
        """Phase to ask for at ``clock``, ``[K, J]``."""
        now = (clock + self.offset) % self.cycle
        return (self.start <= now.unsqueeze(-1) + 1e-4).sum(-1).clamp(min=1) - 1


class Timetable(Controller):
    """Follows one plan per city, or the same plan everywhere."""

    def __init__(self, plan: Plan, decision: float = 1.0) -> None:
        self.plan, self.decision = plan, decision
        self.reset()

    def reset(self) -> None:
        self.clock = 0.0

    def act(self, city: CityMap, reading: Reading) -> Tensor:
        wish = self.plan.phase(self.clock).expand_as(reading.phase)
        self.clock += self.decision
        return obey(wish, reading)


@dataclass(frozen=True)
class Reflexes:
    """How far a junction may move away from the timetable, in seconds. The clock never moves: it always comes back."""

    early: float = 10.0  # leaves a green nobody uses
    late: float = 6.0  # lets the end of a platoon pass
    gap: float = 3.0  # a vehicle closer than this still uses the green
    skip: bool = True  # stays on the current green when nobody asks for the next one


class AssistedTimetable(Timetable):
    """A timetable whose junctions correct themselves by a few seconds, with their own sensors only."""

    def __init__(self, plan: Plan, reflexes: Reflexes | None = None, decision: float = 1.0) -> None:
        super().__init__(plan, decision)
        self.reflexes = reflexes or Reflexes()

    def act(self, city: CityMap, reading: Reading) -> Tensor:
        clock, self.clock = self.clock, self.clock + self.decision
        return obey(correct(self.plan, clock, self.reflexes, city, reading), reading)


def correct(plan: Plan, clock: float, reflexes: Reflexes, city: CityMap, reading: Reading) -> Tensor:
    """Phase of the timetable, brought forward, delayed or skipped after what the sensors see."""
    planned = plan.phase(clock).expand_as(reading.phase)
    count = city.phase_mask.sum(-1).clamp(min=1)
    now = (clock + plan.offset) % plan.cycle
    start = torch.where(plan.start.isinf(), plan.cycle.unsqueeze(-1), plan.start)
    ends = torch.cat([start[..., 1:], plan.cycle.unsqueeze(-1)], -1).expand(*planned.shape, -1)
    begins = start.expand(*planned.shape, -1)
    since = now - begins.gather(-1, planned.unsqueeze(-1)).squeeze(-1)
    left = ends.gather(-1, planned.unsqueeze(-1)).squeeze(-1) - now

    used, asked = _use(city, reading, reflexes.gap)
    busy = used.gather(-1, reading.phase.unsqueeze(-1)).squeeze(-1)
    following = (planned + 1) % count
    wanted = asked.gather(-1, following.unsqueeze(-1)).squeeze(-1)
    needed = asked.gather(-1, planned.unsqueeze(-1)).squeeze(-1)

    here = reading.phase == planned
    ahead = (reading.phase == following) & (left <= reflexes.early)
    leave = here & ~busy & wanted & (left <= reflexes.early)
    stay = ~here & busy & (since < reflexes.late)
    if reflexes.skip:
        stay = stay | (~here & ~needed)
    wish = torch.where(ahead | leave, following, planned)
    return torch.where(stay, reading.phase, wish)


def _use(city: CityMap, reading: Reading, gap: float) -> tuple[Tensor, Tensor]:
    """For every phase ``[B, J, P]``: vehicles that use its green now, and users who ask for it."""
    lanes = (city.serves_lane > 0).float()
    stopped, moving = gather(reading.stopped, city.lanes), gather(reading.moving, city.lanes)
    close = reading.next_arrival[:, city.lanes.clamp(min=0)] < gap
    coming = ((stopped > 0) | close) & (city.lanes >= 0)
    walkers = torch.einsum("bjw,jpw->bjp", gather(reading.walkers, city.walks), (city.serves_walk > 0).float())
    used = torch.einsum("bja,jpa->bjp", coming.float(), lanes) > 0
    asked = torch.einsum("bja,jpa->bjp", stopped + moving, lanes) + walkers > 0
    return used, asked


def save(path: str | Path, plan: Plan, **more) -> None:
    torch.save({f.name: getattr(plan, f.name) for f in fields(Plan)} | {"more": more}, path)


def load(path: str | Path) -> tuple[Plan, dict]:
    raw = torch.load(path, weights_only=True)
    more = raw.pop("more")
    return Plan(**raw), more
