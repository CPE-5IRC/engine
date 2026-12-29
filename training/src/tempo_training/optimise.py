"""Searches the signal plans of a whole district on its digital twin.

Every parallel city tries another plan on the same days. Delay is mostly local, so each junction is
judged on the traffic around it only, and all the junctions are searched at once (evolution
strategy with local credit). The simulator is used offline here, as the model a city would have of itself.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import torch
import warp as wp
from tempo_engine.control.timetable import AssistedTimetable, Plan, Reflexes, load, save
from tempo_sim.city.plans import PlanConfig, fit_plans
from tempo_sim.network.compiled import next_hops
from torch import Tensor

from .environment import TrafficEnv
from .scenario import Scenario
from .scenario import load as load_scenario

TUNE_SEED = 800_000_000
REFLEXES = Reflexes(early=10.0, late=6.0, skip=False)  # the twin plays the plan as the street will


@dataclass(frozen=True)
class Cost:
    """What a second of delay is worth next to the rest, in seconds of delay."""

    stop: float = 10.0  # energy of a new start, about a minute of idling petrol, and its discomfort
    outside: float = 1.0
    walker: float = 0.2  # a guard against plans that forget pedestrians


class Shape:
    """Plans as free numbers: an offset and the logarithm of the share of green of every phase."""

    def __init__(self, env: TrafficEnv) -> None:
        t, dt = env.sim.compiled.tables, env.sim.config.dt
        n = torch.from_numpy(t["n_phases"]).long()
        jun, phases = t["min_green"].shape
        self.mask = torch.arange(phases) < n[:, None]
        self.signals = n > 1
        before = (torch.arange(phases) - 1) % n.clamp(min=1)[:, None]
        change = torch.from_numpy(t["change_steps"]).float() * dt
        self.change = change[torch.arange(jun)[:, None], before, torch.arange(phases)] * self.mask
        # One more second than the minimum: orders come every second, steps are shorter.
        self.shortest = (self.change + torch.from_numpy(t["min_green"]).float() * dt + 1.0) * self.mask

    def encode(self, env: TrafficEnv, net) -> tuple[Tensor, Tensor]:
        """Offsets ``[J]`` and shares ``[J, P]`` of the plan of a network."""
        green = torch.zeros_like(self.shortest)
        for j, node in enumerate(net.junctions):
            for p, phase in enumerate(node.phases):
                green[j, p] = phase.plan_green
        spare = (green + self.change + env.sim.config.dt - self.shortest).clamp(min=0.5)
        offset = torch.tensor([j.plan_offset for j in net.junctions]) + self.change[:, 0]
        return offset, torch.log(spare / 20)

    def decode(self, cycle: Tensor, offset: Tensor, share: Tensor) -> Plan:
        """``cycle`` and ``offset`` are ``[K, J]``, ``share`` is ``[K, J, P]``."""
        spare = (cycle - self.shortest.sum(-1)).clamp(min=0)
        part = share.exp() * self.mask
        window = self.shortest + spare.unsqueeze(-1) * part / part.sum(-1, keepdim=True).clamp(min=1e-6)
        start = (window.cumsum(-1) - window).masked_fill(~self.mask, torch.inf)
        start[..., 0] = 0.0
        real = torch.maximum(cycle, window.sum(-1))
        return Plan(real, offset % real, start)


def flows(env: TrafficEnv) -> dict[tuple[str, str], float]:
    """Mean vehicles per hour from street to street, from the trips and the shortest paths."""
    sim, demand = env.sim, env.sim.demand
    ids, hops, out = sim.compiled.edge_ids, next_hops(sim.compiled), defaultdict(float)
    for entry, rate in demand.entries.items():
        total = sum(demand.od[entry].values())
        for d, target in enumerate(sim.network.exits):
            flow, e = max(rate) * demand.od[entry].get(target, 0.0) / total, ids.index(entry)
            while flow > 0 and hops[d, e] >= 0:
                out[ids[e], ids[hops[d, e]]] += flow
                e = hops[d, e]
    return dict(out)


def region(env: TrafficEnv) -> Tensor:
    """``[J, J]``: junctions whose traffic a junction changes, up to the next lights in both directions."""
    net = env.sim.network
    index = {j.id: k for k, j in enumerate(net.junctions)}
    lights = {k for k, j in enumerate(net.junctions) if len(j.phases) > 1}
    after, before = defaultdict(set), defaultdict(set)
    for a, b in net.neighbours:
        after[index[a]].add(index[b])
        before[index[b]].add(index[a])
    out = torch.eye(len(index))
    for j in lights:
        for links in (after, before):
            seen, todo = set(), [j]
            while todo:
                for k in links[todo.pop()] - seen:
                    seen.add(k)
                    if k not in lights:
                        todo.append(k)
            out[j, list(seen)] = 1.0
    return out


class Meter:
    """True cost per city and junction, read from the twin. A controller never sees it."""

    def __init__(self, env: TrafficEnv, cost: Cost) -> None:
        self.env, self.cost = env, cost
        t = env.sim.compiled.tables
        self.junction = torch.from_numpy(t["el_junction"]).long()
        self.limit = torch.from_numpy(t["el_speed"]).float()
        self.total = torch.zeros(env.sim.cities, len(env.sim.network.junctions) + 1)
        self.rolling = None

    def add(self, seconds: float) -> None:
        v = self.env.sim._vehicles
        el, speed = wp.to_torch(v.el).long(), wp.to_torch(v.speed)
        here = el >= 0
        lost = (1 - speed / self.limit[el.clamp(min=0)]).clamp(min=0) * seconds
        rolling = speed > 1.0
        if self.rolling is not None:
            lost = lost + self.cost.stop * (self.rolling & ~rolling)
        self.rolling = rolling & here
        where = self.junction[el.clamp(min=0)]
        where = torch.where(where >= 0, where, self.total.shape[1] - 1)
        self.total.scatter_add_(1, where, lost * here)
        load = self.env.load()
        self.total[:, :-1] += (load[..., 1] * self.cost.outside + load[..., 2] * self.cost.walker) * seconds


def simulate(env: TrafficEnv, controller, seeds, scale, seconds: float, cost: Cost | None = None) -> Tensor:
    """Cost ``[B, J + 1]`` of an episode, the last column being the streets that leave the city."""
    reading, meter = env.reset(seeds, scale=scale), Meter(env, cost or Cost())
    if controller:
        controller.reset()
    for k in range(round(seconds)):
        reading, _ = env.step(controller.act(env.city, reading) if controller else None, 1.0)
        if k % 2:
            meter.add(2.0)
    return meter.total


def starting_plans(env: TrafficEnv, shape: Shape, cycles: list[float]) -> tuple[Tensor, Tensor, Tensor]:
    """The usual method, TRANSYT-like, for several cycles."""
    turns, sim = flows(env), env.sim
    offsets, shares = [], []
    for c in cycles:
        offset, share = shape.encode(env, fit_plans(sim.network, turns, sim.config, PlanConfig(cycle=c)))
        offsets.append(offset)
        shares.append(share)
    cycle = torch.tensor(cycles)[:, None].expand(-1, len(shape.signals))
    return cycle, torch.stack(offsets), torch.stack(shares)


@dataclass(frozen=True)
class Search:
    generations: int = 25  # steps shrink until the last one
    stop: int | None = None  # ends the search before
    candidates: int = 12  # plans per day, half of them mirrored
    days: int = 4  # per generation, always new ones
    seconds: float = 2400.0
    offset_step: tuple[float, float] = (8.0, 2.5)  # s, first and last generation
    share_step: tuple[float, float] = (0.35, 0.12)
    rate: float = 1.0


def improve(env, shape: Shape, plan, scale: float, cfg: Search, keep=None, log=print):
    """Evolution strategy with one credit per junction. ``plan`` is a triple ``cycle, offset, share`` of ``[J]``."""
    cycle, offset, share = (x.clone() for x in plan)
    near, rng = region(env), torch.Generator().manual_seed(round(scale * 100))
    half, n = cfg.candidates // 2, cfg.candidates
    rank = torch.log(torch.tensor(n / 2 + 0.5)) - torch.log(torch.arange(1, n + 1).float())
    weight = rank.clamp(min=0) / rank.clamp(min=0).sum()
    seen_offset, seen_share = [], []
    for g in range(cfg.stop or cfg.generations):
        done = g / max(1, cfg.generations - 1)
        step_o, step_s = (a * (b / a) ** done for a, b in (cfg.offset_step, cfg.share_step))
        # Each day has its own candidates: a junction then meets more variants, compared within a day.
        eps_o = torch.randn(cfg.days, half, *offset.shape, generator=rng)
        eps_s = torch.randn(cfg.days, half, *share.shape, generator=rng)
        eps_o, eps_s = (torch.cat([e, -e], 1).flatten(0, 1) for e in (eps_o, eps_s))
        tried = shape.decode(cycle.expand(len(eps_o), -1), offset + step_o * eps_o, share + step_s * eps_s)
        seeds = (TUNE_SEED + 1000 + g * cfg.days + np.arange(cfg.days)).repeat(n)
        cost = simulate(env, AssistedTimetable(tried, REFLEXES), seeds, scale, cfg.seconds)
        score = (cost[:, :-1] @ near.T).view(cfg.days, n, -1)
        order = score.argsort(1).argsort(1)  # rank of each candidate, by day and junction
        w = weight[order].flatten(0, 1) / cfg.days
        offset += cfg.rate * step_o * (w * eps_o).sum(0) * shape.signals
        share += cfg.rate * step_s * (w.unsqueeze(-1) * eps_s).sum(0) * shape.mask
        seen_offset.append(offset.clone())
        seen_share.append(share.clone())
        log(f"x{scale:g} generation {g + 1}: {cost.sum(1).mean() / 3600:.2f} h lost", flush=True)
        last = max(1, g // 4)  # the mean of the last plans is steadier than the last one
        found = cycle, torch.stack(seen_offset[-last:]).mean(0), torch.stack(seen_share[-last:]).mean(0)
        if keep:
            keep(found)
    return found


def halve(env, shape: Shape, plan, scale: float, cfg: Search, rounds: int = 4, log=print):
    """Gives half the cycle to the junctions that lose less with it.

    One busy junction imposes a long cycle on the whole district. Half of it keeps the coordination,
    every second time, and red lights last half as long. A third of the junctions is halved in every city,
    with several offsets, and each one keeps what works best around it.
    """
    cycle, offset, share = (x.clone() for x in plan)
    near, rng = region(env), torch.Generator().manual_seed(1)
    able = shape.signals & (shape.shortest.sum(-1) <= cycle / 2)
    n = cfg.candidates * cfg.days
    short, scores, moves = [], [], []
    for r in range(rounds):
        half = (torch.rand(n, len(cycle), generator=rng) < 0.33) & able
        move = torch.randint(0, 4, (n, len(cycle)), generator=rng)  # quarters of the half cycle
        tried = shape.decode(
            torch.where(half, cycle / 2, cycle), offset + half * move * cycle / 8, share.expand(n, -1, -1)
        )
        seeds = (TUNE_SEED + 500 + r * cfg.days + np.arange(cfg.days)).repeat(cfg.candidates)
        cost = simulate(env, AssistedTimetable(tried, REFLEXES), seeds, scale, cfg.seconds)[:, :-1] @ near.T
        by_day = cost.view(cfg.days, cfg.candidates, -1)
        scores.append((by_day - by_day.mean(1, keepdim=True)).flatten(0, 1))
        short.append(half)
        moves.append(move)
    short, scores, moves = torch.cat(short), torch.cat(scores), torch.cat(moves)

    def mean(chosen: Tensor) -> Tensor:
        return (scores * chosen).sum(0) / chosen.sum(0).clamp(min=1)

    options = torch.stack([mean(short & (moves == m)) for m in range(4)])
    best, move = options.min(0)
    # The best of four noisy means flatters itself, so it must win by two standard errors.
    doubt = scores.std(0) * (1 / (short & (moves == 0)).sum(0).clamp(min=1) + 1 / (~short).sum(0)).sqrt()
    take = able & (best < mean(~short) - 2 * doubt)
    log(f"x{scale:g}: {int(take.sum())} of {int(able.sum())} junctions take half the cycle", flush=True)
    return torch.where(take, cycle / 2, cycle), offset + take * move * cycle / 8, share


def compare(env, plans: Plan, days: int, scale: float, seconds: float, seed: int = TUNE_SEED) -> Tensor:
    """Cost in hours of every plan, ``[K, days]``, on the same days."""
    k = len(plans.cycle)
    rows = torch.arange(k).repeat_interleave(days)
    seeds = np.tile(seed + np.arange(days), k)
    return simulate(env, AssistedTimetable(plans[rows], REFLEXES), seeds, scale, seconds).sum(1).view(k, days) / 3600


def world(scenario: Scenario, cities: int) -> TrafficEnv:
    return replace(scenario, decision=1.0).environment(cities, "cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output", help="file of the plan found")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--cycles", type=float, nargs="+", default=[50, 60, 70, 80, 90])
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--stop", type=int, help="end after this many generations, with the same steps")
    parser.add_argument("--minutes", type=float, default=40, help="length of the days simulated")
    parser.add_argument("--halve", action="store_true", help="let quiet junctions run twice per cycle")
    parser.add_argument("--start", help="plan to improve, instead of the usual method")
    args = parser.parse_args()
    torch.set_num_threads(1)
    scenario, _ = load_scenario(args.config)
    search = Search(generations=args.generations, stop=args.stop, seconds=args.minutes * 60)
    if args.start:
        _, more = load(args.start)
        env = world(scenario, 1)
        shape = Shape(env)
        chosen = more["cycle"], more["offset"], more["share"]
    else:
        env = world(scenario, 4 * len(args.cycles))
        shape = Shape(env)
        plans = starting_plans(env, shape, args.cycles)
        hours = compare(env, shape.decode(*plans), 4, args.scale, search.seconds).mean(1)
        for c, h in zip(args.cycles, hours.tolist(), strict=True):
            print(f"x{args.scale:g} usual method, cycle {c:g} s: {h:.2f} h lost", flush=True)
        chosen = tuple(x[int(hours.argmin())] for x in plans)
    env = world(scenario, search.candidates * search.days)
    if args.halve:
        halved = halve(env, shape, chosen, args.scale, search)
        both = shape.decode(*(torch.stack(x) for x in zip(chosen, halved, strict=True)))
        full, half = (
            compare(env, both, search.candidates * search.days // 2, args.scale, search.seconds).mean(1).tolist()
        )
        print(f"x{args.scale:g} single cycles {full:.2f} h lost, half cycles {half:.2f} h lost", flush=True)
        chosen = halved if half < full else chosen

    def keep(found) -> None:
        cycle, offset, share = found
        plan = shape.decode(cycle[None], offset[None], share[None])
        save(args.output, plan, cycle=cycle, offset=offset, share=share, scale=args.scale)

    improve(env, shape, chosen, args.scale, search, keep)


if __name__ == "__main__":
    main()
