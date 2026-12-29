"""The only module that knows both sides: it presents the simulation as a city to control."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp
from tempo_engine.control import CityMap, Reading
from tempo_sim import Network, Simulation
from torch import Tensor

from .situations import Day, levels


def _pad(rows: list[list[int]]) -> np.ndarray:
    out = np.full((len(rows), max([1, *map(len, rows)])), -1, np.int64)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def city_map(net: Network) -> CityMap:
    """Translates a network into the tables controllers use, in the order of the sensors."""
    lane = {key: i for i, key in enumerate(net.lanes)}
    junction = {j.id: i for i, j in enumerate(net.junctions)}
    leaving: dict[int, list] = {}
    for m in net.movements:
        leaving.setdefault(lane[m.from_edge, m.from_lane], []).append(m)
    approaches: list[list[int]] = [[] for _ in junction]
    for i in sorted(leaving):
        approaches[junction[leaving[i][0].junction]].append(i)
    crossings = [[w for w, c in enumerate(net.crosswalks) if c.junction == j] for j in junction]
    lanes, walks = _pad(approaches), _pad(crossings)
    reached = _pad([sorted({lane[m.to_edge, m.to_lane] for m in leaving.get(i, [])}) for i in range(len(lane))])

    phases = max([1, *(len(j.phases) for j in net.junctions)])
    serves_lane = np.zeros((len(junction), phases, lanes.shape[1]), np.float32)
    serves_walk = np.zeros((len(junction), phases, walks.shape[1]), np.float32)
    phase_mask = np.zeros((len(junction), phases), bool)
    for j, node in enumerate(net.junctions):
        for p, phase in enumerate(node.phases):
            phase_mask[j, p] = True
            for a, i in enumerate(approaches[j]):
                serves_lane[j, p, a] = np.mean([m.group in phase.green for m in leaving[i]])
            for k, w in enumerate(crossings[j]):
                serves_walk[j, p, k] = net.crosswalks[w].group in phase.green
    neighbours = np.array([[junction[a], junction[b]] for a, b in net.neighbours], np.int64).reshape(-1, 2)
    after = np.where(lanes[..., None] >= 0, reached[lanes], -1)
    tables = (lanes, walks, after, serves_lane, serves_walk, phase_mask, neighbours)
    return CityMap(*map(torch.from_numpy, tables))


@dataclass(frozen=True)
class RewardConfig:
    """Cost of one second lost by a user, summed over the users of a junction."""

    vehicle: float = 1.0  # stopped or slowed down
    outside: float = 1.0  # vehicles that could not enter the city yet
    walker: float = 0.5
    neighbours: float = 0.0  # share of the cost of each neighbour that a junction also pays
    city: float = 0.0  # same, for the mean cost of the whole city
    scale: float = 20.0


class TrafficEnv:
    """Steps of one decision. Rewards come from the true state, readings from the sensors."""

    def __init__(self, sim: Simulation, decision: float = 5.0, reward: RewardConfig | None = None) -> None:
        reward = reward or RewardConfig()
        self.sim, self.decision, self.reward = sim, decision, reward
        self.city = city_map(sim.network).to(wp.device_to_torch(sim.device))
        weights = torch.tensor([reward.vehicle, reward.outside, reward.walker]) / reward.scale
        self._weights = weights.to(self.city.lanes.device)

    def reset(self, seeds: int | Iterable[int] = 0, **kwargs) -> Reading:
        self.sim.reset(seeds, **kwargs)
        return self.read()

    def begin(self, days: list[Day], cities: Iterable[int] | None = None) -> Reading:
        """Starts a day in each city, or in some of them."""
        rows = list(range(self.sim.cities) if cities is None else cities)
        scale = np.stack([levels(day, self.sim.entries, self.sim.demand) for day in days])
        self.sim.reset([d.seed for d in days], cities=rows, scale=scale, start=[d.start for d in days])
        for street in {d.closed for d in days} - {None}:
            self.sim.set_closed(street, cities=[c for c, d in zip(rows, days, strict=True) if d.closed == street])
        return self.read()

    def step(self, orders: Tensor | None, seconds: float | None = None) -> tuple[Reading, Tensor]:
        """Applies ``orders[city, junction]`` and returns the next reading and the reward per junction.

        Without orders, the city follows its own fixed plan. ``seconds`` replaces the time between decisions.
        """
        if orders is not None:
            orders = wp.from_torch(orders.to(torch.int32).contiguous())
        self.sim.advance(orders, seconds or self.decision)
        own = -(self.load() @ self._weights)
        up, down = self.city.neighbours.T
        cost = own.index_add(1, up, own[:, down], alpha=self.reward.neighbours)
        cost = cost.index_add(1, down, own[:, up], alpha=self.reward.neighbours)
        return self.read(), cost + self.reward.city * own.mean(1, keepdim=True)

    def load(self) -> Tensor:
        """True load per junction ``[B, J, 3]``: time lost by vehicles, vehicles kept outside, pedestrians."""
        load = self.sim.load()
        return torch.stack([wp.to_torch(x) for x in (load.lost, load.outside, load.walkers)], -1)

    def read(self) -> Reading:
        """Copies the sensors: the simulation overwrites its arrays at the next step."""
        o = self.sim.observe()

        def copy(name: str) -> Tensor:
            return wp.to_torch(getattr(o, name)).clone()

        return Reading(
            stopped=copy("stopped"),
            moving=copy("moving"),
            next_arrival=copy("next_arrival"),
            fastest=copy("fastest"),
            passages=copy("passages"),
            age=copy("age"),
            walkers=copy("walkers"),
            walk_wait=copy("walkers_wait"),
            phase=copy("phase").long(),
            phase_time=copy("phase_time"),
            changing=copy("changing") > 0,
            allowed=copy("allowed") > 0,
        )
