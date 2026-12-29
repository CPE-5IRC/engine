"""Turns readings into the inputs of the policies. Used as is in training and in service."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from ..city import CityMap, Reading, gather
from ..planner import PlanMap

LANE_FEATURES = 7
WALK_FEATURES = 2
PHASE_FEATURES = 3
PLACE_FEATURES = 7
AHEAD = (0.0, 5.0, 10.0, 20.0, 30.0, 45.0)  # s, instants at which the plan is read
PLAN_FEATURES = len(AHEAD)
FLOWS = 3  # arrivals, departures and stopped vehicles
TREND = 120  # decisions over which the usual arrivals are averaged, 10 min


@dataclass(frozen=True)
class Features:
    """Values around one. N approach lanes, see ``CityMap.approaches``."""

    lanes: Tensor  # [B, N, LANE_FEATURES] now
    history: Tensor  # [B, N, K * FLOWS] last K decisions, latest first
    trend: Tensor  # [B, N] usual arrivals in one decision, vehicles
    walks: Tensor  # [B, J, W, WALK_FEATURES]
    phases: Tensor  # [B, J, P, PHASE_FEATURES]
    allowed: Tensor  # [B, J, P]
    place: Tensor  # [B, N, PLACE_FEATURES] the street and its usual traffic, zero when unknown
    plan: Tensor  # [B, S, P, PLAN_FEATURES] what the plan of the city asks for, zero when unknown

    def __getitem__(self, rows: Tensor) -> Features:
        return Features(*(getattr(self, f.name)[rows] for f in fields(self)))

    @staticmethod
    def cat(parts: list[Features]) -> Features:
        return Features(*(torch.cat([getattr(p, f.name) for p in parts]) for f in fields(Features)))


class Observer:
    """Remembers what each approach saw in the last ``memory`` decisions."""

    def __init__(
        self, city: CityMap, cities: int, memory: int, streets: PlanMap | None = None, decision: float = 5.0
    ) -> None:
        """``streets`` is only needed by the policies that know their city."""
        self.city, self.streets, self.decision = city, streets, decision
        lane, _, _ = city.approaches
        self._history = torch.zeros(cities, len(lane), memory, FLOWS, device=lane.device)
        self._trend = torch.zeros(cities, len(lane), device=lane.device)
        self._counted = torch.zeros(cities, len(lane), 2, device=lane.device)  # upstream and stop line loops
        self._age = torch.zeros(cities, 1, device=lane.device)

    def reset(self, cities: Tensor) -> None:
        """Forgets the past of some cities. Works on copies, earlier features may still be in use."""
        for name in ("_history", "_trend", "_counted", "_age"):
            state = getattr(self, name).clone()
            state[cities] = 0.0
            setattr(self, name, state)

    @property
    def arrived(self) -> Tensor:
        """Vehicles seen by the upstream loops since the start, ``[B, N]``."""
        return self._counted[..., 0]

    def __call__(self, r: Reading) -> Features:
        lane, junction, slot = self.city.approaches
        counted = r.passages[:, lane][..., [-1, 0]].float()
        flows = torch.cat([counted - self._counted, r.stopped[:, lane, None] / 5], -1)
        self._counted, self._age = counted, self._age + 1
        if self._history.shape[2]:
            self._history = torch.cat([flows.unsqueeze(2), self._history[:, :, :-1]], 2)
        # A plain mean at first, then a moving one.
        self._trend = self._trend + (flows[..., 0] - self._trend) / self._age.clamp(max=TREND)

        green = self.city.serves_lane[junction, r.phase[:, junction], slot] * ~r.changing[:, junction]
        lanes = torch.stack(
            [
                r.stopped[:, lane] / 10,
                r.moving[:, lane] / 5,
                torch.exp(-r.next_arrival[:, lane] / 5),
                r.fastest[:, lane] / 14,
                (r.age[:, lane] / 60).clamp(max=1),
                green,
                green * r.phase_time[:, junction] / 30,
            ],
            -1,
        ).float()
        walks = torch.stack([gather(r.walkers, self.city.walks) / 5, gather(r.walk_wait, self.city.walks) / 60], -1)
        current = nn.functional.one_hot(r.phase, self.city.phase_mask.shape[1])
        phases = [current, current * (r.phase_time / 30).unsqueeze(-1), current * r.changing.unsqueeze(-1)]
        return Features(
            lanes,
            self._history.flatten(2),
            self._trend,
            walks.float(),
            torch.stack(phases, -1).float(),
            r.allowed,
            *self._known(r, lane),
        )

    def _known(self, r: Reading, lane: Tensor) -> tuple[Tensor, Tensor]:
        """What the city knows of its streets, next to what happens now."""
        s, cities = self.streets, len(r.phase)
        if s is None:
            shape = len(self.city.signals), self.city.phase_mask.shape[1], PLAN_FEATURES
            nothing = torch.zeros((), device=lane.device)
            return nothing.expand(cities, len(lane), PLACE_FEATURES), nothing.expand(cities, *shape)
        up, down = s.links
        filled = (r.stopped[:, lane] / s.room).float()
        ahead = torch.zeros_like(filled).index_add_(1, up, filled[:, down] * s.share)
        fixed = torch.stack([s.room / 20, s.travel / 20, s.entry.float(), s.flow * 10], -1).expand(cities, -1, -1)
        today = torch.log((self._trend / self.decision + 0.01) / (s.flow + 0.01))
        place = torch.cat([fixed, torch.stack([filled, ahead, today], -1)], -1)
        instants = (self._age - 1) * self.decision + torch.tensor(AHEAD, device=lane.device)
        plan = nn.functional.one_hot(s.wanted(instants), self.city.phase_mask.shape[1])  # [S, B, AHEAD, P]
        return place.float(), plan.permute(1, 0, 3, 2).float()
