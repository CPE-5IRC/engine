"""Draws days that differ from the one the plan of the city was made for.

A real city drifts: hours, seasons, new habits, works. The fixed plan does not know, nor do the controllers:
they only see it through their sensors. Some closed streets are kept aside, so that a test never shows
a situation met in training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from tempo_sim import Demand
from tempo_sim.network.compiled import CompiledNetwork, next_hops

if TYPE_CHECKING:
    from .environment import TrafficEnv
    from .scenario import Scenario

KEPT = 4  # one street out of four is only closed in the tests


@dataclass(frozen=True)
class SituationConfig:
    starts: tuple[float, ...] = (0.0,)  # times of the demand at which a day may begin, s
    drift: float = 0.0  # highest spread of the traffic of the entries around its past level, for good
    closure: float = 0.0  # share of the days with a closed street
    closed_flow: tuple[float, float] = (150.0, 700.0)  # vehicles per hour of a street that may be closed


@dataclass(frozen=True)
class Day:
    seed: int
    scale: float = 1.0
    start: float = 0.0
    drift: float = 0.0
    closed: str | None = None


def levels(day: Day, entries: list[str], demand: Demand) -> np.ndarray:
    """Demand multiplier of each entry. A drift moves the traffic around, its total does not change."""
    spread = np.exp(np.random.default_rng([day.seed, 7]).normal(0.0, 1.0, len(entries)) * day.drift)
    flows = [demand.entries[e] for e in entries]
    flow = np.array([f[min(int(day.start / demand.bin_seconds), len(f) - 1)] for f in flows])
    return day.scale * spread * flow.sum() / (spread * flow).sum()


def closable(compiled: CompiledNetwork, demand: Demand, flow: tuple[float, float]) -> list[str]:
    """Streets busy enough to matter, that every trip can avoid."""
    net, ids = compiled.network, compiled.edge_ids
    index = {e: i for i, e in enumerate(ids)}
    trips = [
        (index[a], net.exits.index(b), demand.entries[a][0] * share / total)
        for a, to in demand.od.items()
        for total in [sum(_first(v) for v in to.values())]
        for b, share in ((b, _first(v)) for b, v in to.items())
        if total > 0
    ]

    def follow(hops: np.ndarray) -> tuple[np.ndarray, bool]:
        used, complete = np.zeros(len(ids)), True
        for at, d, n in trips:
            used[at] += n
            while hops[d, at] >= 0:
                at = hops[d, at]
                used[at] += n
            complete &= ids[at] == net.exits[d]
        return used, complete

    used, _ = follow(next_hops(compiled))
    ends = {*net.entries, *net.exits}
    busy = [e for e in ids if e not in ends and flow[0] <= used[index[e]] <= flow[1]]
    return [e for e in busy if follow(next_hops(compiled, frozenset([index[e]])))[1]]


def _first(share: float | tuple[float, ...]) -> float:
    return share[0] if isinstance(share, tuple) else share


class Calendar:
    """Draws the days of a training run, or those of a test with ``kept``."""

    def __init__(
        self,
        cfg: SituationConfig,
        scales: tuple[float, float],
        streets: list[str],
        *,
        seed: int = 0,
        kept: bool = False,
    ) -> None:
        self.cfg, self.scales = cfg, scales
        self.streets = [s for i, s in enumerate(streets) if (i % KEPT == KEPT - 1) == kept]
        self._rng = np.random.default_rng(seed)

    def draw(self, seeds: list[int]) -> list[Day]:
        rng, cfg = self._rng, self.cfg
        return [
            Day(
                seed,
                scale=float(rng.uniform(*self.scales)),
                start=float(rng.choice(cfg.starts)),
                drift=float(rng.uniform(0, cfg.drift)),
                closed=str(rng.choice(self.streets)) if self.streets and rng.random() < cfg.closure else None,
            )
            for seed in seeds
        ]


class Days:
    """New days without end for a training run. Two runs with different seeds never share one."""

    def __init__(self, scenario: Scenario, env: TrafficEnv, seed: int) -> None:
        roads = closable(env.sim.compiled, env.sim.demand, scenario.situations.closed_flow)
        self._calendar = Calendar(scenario.situations, scenario.demand_range, roads, seed=seed)
        self._next = seed * 1_000_000

    def __call__(self, count: int) -> list[Day]:
        self._next += count
        return self._calendar.draw(list(range(self._next - count, self._next)))
