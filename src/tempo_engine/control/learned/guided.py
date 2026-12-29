"""Learned planner. The planner prices its schedules, a small network corrects these prices from experience.

The correction is zero before training: the controller then decides exactly like the planner. What it does
better or worse afterwards was learned. It can weigh what a formula limited to 90 s cannot see, such as
a queue that will block the next street in five minutes.

Every junction and every schedule shares the same weights, so the policy does not depend on the city.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import torch
from torch import Tensor, nn

from ..city import CityMap, Reading, gather
from ..planner import PARTS, Options, PlanMap, Planner, PlannerConfig, best, by_order
from .local import mlp

SCHEDULE_FEATURES = len(PARTS) + 5
JUNCTION_FEATURES = len(PARTS) + 12


def squash(cost: Tensor) -> Tensor:
    """Seconds, from very small to very large, as values around one."""
    return cost.sign() * torch.log1p(cost.abs() / 10)


@dataclass(frozen=True)
class Choice:
    """What a junction looks at before it chooses."""

    schedules: Tensor  # [B, S, K, SCHEDULE_FEATURES] compared with the plan
    junctions: Tensor  # [B, S, JUNCTION_FEATURES]
    prior: Tensor  # [B, S, K] preference of the planner, 0 for its favourite
    order: Tensor  # [B, S, K] phase the junction would really get now

    def __getitem__(self, rows: Tensor) -> Choice:
        return Choice(*(getattr(self, f.name)[rows] for f in fields(self)))

    @staticmethod
    def cat(parts: list[Choice]) -> Choice:
        return Choice(*(torch.cat([getattr(p, f.name) for p in parts]) for f in fields(Choice)))


class GuidedPolicy(nn.Module):
    """Scores the schedules of each junction. With ``rounds``, junctions first exchange learned messages."""

    def __init__(self, hidden: int = 64, rounds: int = 2) -> None:
        super().__init__()
        self.hidden, self.rounds = hidden, rounds
        self.junction = mlp(JUNCTION_FEATURES, hidden)
        self.exchanges = nn.ModuleList(mlp(3 * hidden, hidden) for _ in range(rounds))
        self.score = nn.Sequential(
            nn.Linear(hidden + SCHEDULE_FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.correction = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self, near: Tensor, x: Choice) -> Tensor:
        """Score of every schedule ``[B, S, K]``. ``near`` comes from ``routes``."""
        code = self.junction(x.junctions)
        for exchange in self.exchanges:
            code = code + exchange(torch.cat([code, near[0] @ code, near[1] @ code], -1).relu())
        code = code.unsqueeze(2).expand(-1, -1, x.schedules.shape[2], -1)
        return x.prior + self.correction(self.score(torch.cat([code, x.schedules], -1))).squeeze(-1)


def routes(city: CityMap, streets: PlanMap, reach: int = 8) -> Tensor:
    """Traffic exchanged by junctions with signals that follow each other, ``[2, S, S]``, as shares of each row.

    The first table looks downstream, the second one upstream. Lights are often separated by a few junctions
    without signals: vehicles are followed through them, for ``reach`` streets at most.
    """
    _, junction, _ = city.approaches
    up, down = streets.links
    n = len(city.signals)
    where = torch.full((len(city.phase_mask),), -1, device=junction.device)
    where[city.signals] = torch.arange(n, device=junction.device)
    at = where[junction]  # [N] junction with signals at the end of each lane, or -1
    lit = at >= 0
    moving = torch.zeros(n, len(junction), device=junction.device)  # from each junction, vehicles on each lane
    moving[at[lit], lit.nonzero().squeeze(-1)] = streets.flow[lit]
    found = torch.zeros(n, n, device=junction.device)
    for _ in range(reach):
        moving = torch.zeros_like(moving).index_add_(1, down, moving[:, up] * streets.share)
        found = found.index_add_(1, at[lit], moving[:, lit])
        moving = moving * ~lit
    found.fill_diagonal_(0)
    both = torch.stack([found, found.T])
    return both / both.sum(-1, keepdim=True).clamp(min=1e-9)


class GuidedPlanner(Planner):
    """The planner, whose choice is made by a trained policy."""

    def __init__(
        self, streets: PlanMap, policy: GuidedPolicy, config: PlannerConfig | None = None, sharpness: float = 4.0
    ) -> None:
        super().__init__(streets, config)
        self.policy, self.sharpness = policy, sharpness
        self._near: Tensor | None = None

    @torch.no_grad()
    def choose(self, city: CityMap, reading: Reading, options: Options) -> Tensor:
        x = self.look(city, reading, options)
        score = self.policy(self.near(city), x)
        return best(score, x.order, by_order(score, x.order, city.phase_mask.shape[1]).argmax(-1))

    def near(self, city: CityMap) -> Tensor:
        if self._near is None:
            self._near = routes(city, self.streets)
        return self._near

    def look(self, city: CityMap, reading: Reading, options: Options) -> Choice:
        """Inputs of the policy, from the forecast of the planner and from the sensors."""
        cfg, m, signals = self.config, self._memory, city.signals
        parts, total = options.parts, options.parts.sum(-1)
        prior = self.sharpness * options.preference(cfg)

        phase = reading.phase[:, signals]
        order = options.asked(city, reading)
        same = order == phase.unsqueeze(-1)
        now = options.green.gather(3, phase[..., None, None, None].expand(*options.green.shape[:3], 1, self.bins))
        now = now.squeeze(3).unflatten(-1, (3, -1)).mean(-1)  # share of the next 30, 60 and 90 s kept by this phase
        plan = torch.zeros_like(total)
        plan[..., 0] = 1.0
        schedules = torch.cat(
            [squash(parts - parts[..., :1, :]), now, same.unsqueeze(-1), plan.unsqueeze(-1)], -1
        ).float()

        def at_junction(values: Tensor) -> Tensor:
            """Sum over the approaches of each junction with signals."""
            return gather(values, city.signal_lanes).sum(-1)

        lanes, up, down = city.approaches[0], *self.streets.links
        stopped = reading.stopped[:, lanes].float()
        full = torch.zeros_like(stopped).index_reduce_(
            1, up, (stopped / self.streets.room)[:, down], "amax", include_self=True
        )
        usual = at_junction(self.streets.flow.expand_as(m.inflow))
        change = torch.log((m.inflow + 0.01) / (self.streets.flow + 0.01))  # today against past days
        most, least = gather(change, city.signal_lanes).amax(-1), gather(change, city.signal_lanes).amin(-1)
        walkers, waits = gather(reading.walkers, city.walks), gather(reading.walk_wait, city.walks)
        junctions = torch.stack(
            [
                at_junction(stopped) / 20,
                at_junction(options.arriving.sum(-1)) / 20,
                torch.log((at_junction(m.inflow) + 0.02) / (usual + 0.02)),
                most,
                least,
                gather(full, city.signal_lanes).amax(-1),
                squash(at_junction(m.price.mean(-1))),
                walkers.sum(-1)[:, signals] / 10,
                waits.amax(-1)[:, signals] / 60,
                reading.phase_time[:, signals] / 30,
                reading.changing[:, signals],
                phase == 0,
            ],
            -1,
        )
        return Choice(schedules, torch.cat([squash(parts[:, :, 0]), junctions], -1).float(), prior, order)

    @staticmethod
    def load(path: str, streets: PlanMap) -> GuidedPlanner:
        saved = torch.load(path, map_location=streets.plan.device, weights_only=True)
        policy = GuidedPolicy(saved["hidden"], saved["rounds"]).to(streets.plan.device)
        policy.load_state_dict(saved["weights"])
        return GuidedPlanner(streets, policy.eval(), PlannerConfig(**saved["planner"]), saved["sharpness"])

    def save(self, path: str) -> None:
        p = self.policy
        torch.save(
            {
                "hidden": p.hidden,
                "rounds": p.rounds,
                "sharpness": self.sharpness,
                "planner": asdict(self.config),
                "weights": p.state_dict(),
            },
            path,
        )
