"""Scenarios and run settings, read from one TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from tempo_sim import Demand, Network, SimConfig, Simulation, grid, load_config, with_rest

from .environment import RewardConfig, TrafficEnv
from .situations import SituationConfig


@dataclass(frozen=True)
class Scenario:
    """A network (generated or read from a file) and its traffic."""

    network: str | None = None  # path of a saved network, otherwise a grid
    grid: dict = field(default_factory=lambda: {"rows": 1, "cols": 1})
    demand: str | None = None  # path of a saved demand, otherwise ``vehicles`` and ``walkers`` everywhere
    simulation: str | None = None  # path of a simulation configuration
    vehicles: tuple[float, ...] = (400.0,)  # per entry and per hour, for each 15 min
    walkers: float = 100.0  # per crosswalk and per hour
    rest: bool = False  # junctions may keep every light red until someone comes
    variation: float = 0.0  # of each entry from one day to the next, unknown to the fixed plan
    demand_range: tuple[float, float] = (0.5, 1.3)  # multiplier drawn for each training episode
    episode: float = 3600.0
    decision: float = 5.0
    reward: RewardConfig = field(default_factory=RewardConfig)
    situations: SituationConfig = field(default_factory=SituationConfig)  # how days differ from the known one

    def environment(self, cities: int, device: str | None = None) -> TrafficEnv:
        net = Network.load(self.network) if self.network else grid(**self.grid)
        net = with_rest(net) if self.rest else net
        config = load_config(self.simulation) if self.simulation else SimConfig()
        demand = Demand.load(self.demand) if self.demand else Demand.uniform(net, self.vehicles, self.walkers)
        demand = replace(demand, variation=self.variation)
        sim = Simulation(net, demand, config, cities=cities, device=device)
        return TrafficEnv(sim, self.decision, self.reward)

    @property
    def decisions(self) -> int:
        """Decisions in one episode."""
        return round(self.episode / self.decision)


@dataclass(frozen=True)
class PPOConfig:
    level: str = "local"  # see tempo_engine.control.LEVELS
    cities: int = 32
    groups: int = 16  # sets of cities whose episodes end together
    iterations: int = 100
    horizon: int = 64  # decisions per iteration
    epochs: int = 4
    minibatches: int = 4
    learning_rate: float = 1e-3
    final_rate: float = 1.0  # share of the learning rate left at the end, it falls in a straight line
    gamma: float = 0.98
    gae: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_weight: float = 0.5
    forecast_weight: float = 0.5  # only for the levels that forecast
    max_grad: float = 0.5
    hidden: int = 64
    seed: int = 0


def _section(kind: type, raw: dict):
    return kind(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def change(cfg, items: list[str]):
    """The same settings with some values replaced, each written ``name=value``."""
    kinds = {f.name: type(getattr(cfg, f.name)) for f in fields(cfg)}
    given = dict(item.split("=", 1) for item in items)
    if unknown := set(given) - set(kinds):
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    return replace(cfg, **{k: v == "true" if kinds[k] is bool else kinds[k](v) for k, v in given.items()})


def load(path: str | Path) -> tuple[Scenario, PPOConfig]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    if unknown := set(raw) - {"scenario", "ppo", "guided"}:
        raise ValueError(f"unknown sections: {sorted(unknown)}")
    values = raw.get("scenario", {})
    for key, kind in (("reward", RewardConfig), ("situations", SituationConfig)):
        if key in values:
            values[key] = _section(kind, values[key])
    return _section(Scenario, values), _section(PPOConfig, raw.get("ppo", {}))
