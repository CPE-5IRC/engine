"""What the city knows of its own streets, for the planner: its plan, its geometry and the counts of past days."""

from __future__ import annotations

import numpy as np
import torch
from tempo_engine.control.planner import CAMERA, PlanMap
from tempo_sim import Network
from tempo_sim.config import SimConfig
from tempo_sim.network.compiled import compile_network
from torch import Tensor

from .environment import city_map
from .scenario import Scenario

PAST_SEED = 700_000_000  # days seen neither when tuning nor in the final test
VEHICLE = 7.0  # m taken by a stopped vehicle


def _plan(tables: dict[str, np.ndarray], junction: int, phases: int, cycle: int) -> np.ndarray:
    """Phase asked for at each step of the cycle, from the moment the city starts."""
    k, out = int(tables["plan_phase"][junction]), []
    left = tables["plan_green"][junction, k] - tables["plan_timer"][junction]
    while len(out) < cycle:
        out += [k] * int(left)
        following = (k + 1) % phases
        left = tables["change_steps"][junction, k, following] + 1 + tables["plan_green"][junction, following]
        k = following
    return np.array(out[:cycle])


def _shares(links: Tensor, out: Tensor, into: Tensor, rounds: int = 50) -> Tensor:
    """Split of each lane between the next ones that best explains the counts (iterative proportional fitting)."""
    up, down = links
    flow = torch.ones(links.shape[1])
    for _ in range(rounds):
        for lane, count in ((down, into), (up, out)):
            total = torch.zeros_like(count).index_add_(0, lane, flow)
            flow = flow * (count / total.clamp(min=1e-9))[lane]
    total = torch.zeros_like(out).index_add_(0, up, flow)
    return flow / total[up].clamp(min=1e-9)


def known_streets(scenario: Scenario, days: int = 4, scale: float = 0.5, device: str | None = None) -> PlanMap:
    """Counts vehicles at each stop line on a few past days under the plan of the city, then builds the map."""
    env = scenario.environment(days, device)
    env.reset(PAST_SEED, scale=scale)
    reading, _ = env.step(None, seconds=scenario.episode)
    counts = reading.passages[..., 0].float().mean(0).cpu() / scenario.episode / scale
    return plan_map(env.sim.network, env.sim.config, counts).to(env.city.lanes.device)


def plan_map(net: Network, sim: SimConfig, counts: Tensor) -> PlanMap:
    """``counts`` are the vehicles per second at the stop line of every lane."""
    city = city_map(net)
    lanes, _, _ = city.approaches
    where = torch.full((len(net.lanes),), -1)
    where[lanes] = torch.arange(len(lanes))
    edges = {e.id: e for e in net.edges}
    street = [edges[net.lanes[i][0]] for i in lanes.tolist()]
    length, speed = (torch.tensor([getattr(e, k) for e in street]) for k in ("length", "speed"))

    index = {key: i for i, key in enumerate(net.lanes)}
    pairs = {
        (int(where[index[m.from_edge, m.from_lane]]), int(where[index[m.to_edge, k]]))
        for m in net.movements
        for k in range(edges[m.to_edge].lanes)  # drivers change lanes along the street
    }
    links = torch.tensor(sorted(p for p in pairs if min(p) >= 0)).T
    flow = counts[lanes] + 1e-5
    share = _shares(links, flow, flow)
    leaving = _exit_share(net, index, where, links, flow)

    tables, signals = compile_network(net, sim).tables, city.signals.tolist()
    counts_of = city.phase_mask.sum(-1)
    steps = {
        j: sum(int(tables["plan_green"][j, k] + tables["change_steps"][j, k, (k + 1) % n]) + 1 for k in range(n))
        for j in signals
        for n in [int(counts_of[j])]
    }
    if len(set(steps.values())) != 1:
        raise ValueError("the junctions of the plan must share one cycle")
    cycle = next(iter(steps.values()))
    plan = np.stack([_plan(tables, j, int(counts_of[j]), cycle) for j in signals])
    return PlanMap(
        travel=length / speed,
        seen=length.clamp(max=CAMERA) / speed,
        speed=speed,
        room=length / VEHICLE,
        entry=torch.tensor([e.id in set(net.entries) for e in street]),
        links=links,
        share=share * leaving,
        flow=flow,
        change=torch.from_numpy(tables["change_steps"][signals] * sim.dt).float(),
        min_green=torch.from_numpy(tables["min_green"][signals] * sim.dt).float(),
        plan=torch.from_numpy(plan),
        step=sim.dt,
    )


def _exit_share(net: Network, index: dict, where: Tensor, links: Tensor, flow: Tensor) -> Tensor:
    """Share of the vehicles of each link's origin that stay in the city, from its number of ways out."""
    stay, ways = torch.zeros(len(flow)), torch.zeros(len(flow))
    exits = set(net.exits)
    for m in net.movements:
        lane = int(where[index[m.from_edge, m.from_lane]])
        ways[lane] += 1
        stay[lane] += m.to_edge not in exits
    return (stay / ways.clamp(min=1))[links[0]]
