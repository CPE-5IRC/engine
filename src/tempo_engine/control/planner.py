"""Predictive planner: every junction forecasts its arrivals, compares schedules and tells its neighbours.

The city already has a coordinated plan. A junction only leaves it for a short excursion, which always comes
back to the clock of the plan, and only when the forecast gain is clear. Coordination is therefore never lost.
Two messages travel between neighbours at each decision, so news moves one junction further every time:

- downstream, the vehicles a junction is about to release, before any sensor sees them;
- upstream, the price of one more vehicle at each future instant: the time it would wait and the energy of its
  stop. A junction releases its platoons when the next one can take them.

Extra letters used in shapes: S junctions with signals, N approach lanes, E links between lanes, K schedules,
H bins of the forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

from .city import CityMap, Controller, Reading, obey
from .timetable import Plan

BIN = 2.5  # s
CAMERA = 75.0  # m seen before each stop line
RECENT = 300.0  # s, over which flows are averaged
SEEN = 0.92  # share of the vehicles a camera counts


@dataclass(frozen=True)
class PlanMap:
    """What a city knows of its own streets and lights. Lanes are in the order of ``CityMap.approaches``."""

    travel: Tensor  # [N] s to drive along the street at the limit
    seen: Tensor  # [N] s to drive along the part seen by the camera
    speed: Tensor  # [N] m/s
    room: Tensor  # [N] vehicles that fit in the lane
    entry: Tensor  # [N] bool, lanes where traffic enters the city
    links: Tensor  # [2, E] lanes (from, to) that follow each other
    share: Tensor  # [E] share of the vehicles of a lane that take the link, from past days
    flow: Tensor  # [N] vehicles per second on past days
    change: Tensor  # [S, P, P] s between two greens
    min_green: Tensor  # [S, P] s
    plan: Tensor  # [S, C] phase the plan of the city asks for, at each step of its cycle
    step: float  # s, of ``plan``

    def to(self, device: torch.device | str) -> PlanMap:
        tensors = {f.name: getattr(self, f.name).to(device) for f in fields(self) if f.name != "step"}
        return replace(self, **tensors)

    def following(self, plan: Plan, signals: Tensor) -> PlanMap:
        """The same streets with another plan, whose cycles all divide the longest one."""
        steps = torch.arange(round(float(plan.cycle.max()) / self.step), device=plan.cycle.device) * self.step
        return replace(self, plan=torch.stack([plan.phase(t)[0, signals] for t in steps], 1))

    def wanted(self, seconds: Tensor) -> Tensor:
        """Phase of the plan at each instant, ``[S, *seconds.shape]``."""
        return self.plan[:, (seconds / self.step).round().long() % self.plan.shape[1]]


@dataclass(frozen=True)
class PlannerConfig:
    decision: float = 5.0  # s between two calls
    horizon: float = 90.0  # s
    saturation: float = 0.36  # vehicles per second and per lane at green
    minor: float = 0.25  # same, on lanes without a light
    crossing: float = 3.0  # s lost by a platoon that crosses a junction, on top of the drive at the limit
    lost: float = 1.5  # s of green lost when a queue starts
    stop: float = 0.1  # price of a stop, in s of waiting for each (m/s)2: its kinetic energy
    walker: float = 0.5  # price of one second of a pedestrian
    walkers: float = 0.01  # pedestrians expected per second and per crosswalk
    blocking: float = 3.0  # price of one second of a vehicle that no longer fits in the street
    downstream: float = 1.0  # weight of the prices sent by the next junctions
    margin: float = 0.05  # share of the cost to save before leaving the plan
    least: float = 10.0  # s to save before leaving the plan
    first: tuple[float, ...] = (0, 5, 10, 15, 20, 30, 45)  # s before an excursion
    then: tuple[float, ...] = (0, 10, 15, 25, 40)  # s of an excursion
    adapt: bool = False  # correct the turns of past days with the counts of the last minutes
    announce: bool = True  # tell the next junctions what is about to be released


PARTS = ("waiting", "stops", "downstream", "blocking", "left", "walkers")  # what a schedule costs


@dataclass(frozen=True)
class Options:
    """Schedules a junction may choose from. Number 0 is the plan."""

    arriving: Tensor  # [B, N, H] forecast arrivals
    green: Tensor  # [B, S, K, P, H]
    order: Tensor  # [B, S, K] phase to ask for now
    parts: Tensor  # [B, S, K, len(PARTS)] cost of each schedule, s

    def handicap(self, cfg: PlannerConfig) -> Tensor:
        """Cost of each schedule ``[B, S, K]``, once what it takes to leave the plan is added."""
        cost = self.parts.sum(-1)
        price = (cfg.least + cfg.margin * cost[..., :1]).expand_as(cost).clone()
        price[..., 0] = 0.0
        return cost + price

    def preference(self, cfg: PlannerConfig) -> Tensor:
        """0 for the best schedule, below for the others. One unit is what it takes to leave the plan."""
        price = self.handicap(cfg)
        unit = cfg.least + cfg.margin * self.parts[..., :1, :].sum(-1)
        return -(price - price.amin(-1, keepdim=True)) / unit

    def asked(self, city: CityMap, reading: Reading) -> Tensor:
        """Phase each junction would really get now with each schedule, ``[B, S, K]``."""
        allowed = reading.allowed[:, city.signals].gather(-1, self.order)
        return torch.where(allowed, self.order, reading.phase[:, city.signals].unsqueeze(-1))


def by_order(score: Tensor, order: Tensor, phases: int) -> Tensor:
    """Best score of the schedules that ask for each phase now ``[B, S, P]``, minus infinity when none does.

    Most schedules only differ later, and are decided again in five seconds. What a junction really chooses
    is the phase it asks for now, so this is what is learned.
    """
    empty = torch.full((*order.shape[:2], phases), -torch.inf, device=score.device, dtype=score.dtype)
    return empty.scatter_reduce(-1, order, score, "amax", include_self=True)


def best(score: Tensor, order: Tensor, wanted: Tensor) -> Tensor:
    """Preferred schedule among those that ask for the phase ``wanted[B, S]``."""
    return score.masked_fill(order != wanted.unsqueeze(-1), -torch.inf).argmax(-1)


@dataclass
class _Memory:
    clock: Tensor  # [B, 1] s
    passed: Tensor  # [B, N, 2] counters of the loops at the last reading, at the stop line and upstream
    past: Tensor  # [B, N, H] vehicles released in each past bin
    release: Tensor  # [B, N, H] vehicles about to be released
    price: Tensor  # [B, N, H] cost of one more arrival
    queue: Tensor  # [B, N, H] forecast queue
    inflow: Tensor  # [B, N] recent flow upstream, vehicles per second
    outflow: Tensor  # [B, N] same, at the stop line
    share: Tensor  # [B, E] share of the vehicles of a lane that take each link, as it seems today


class Planner(Controller):
    def __init__(self, streets: PlanMap, config: PlannerConfig | None = None) -> None:
        self.streets, self.config = streets, config or PlannerConfig()
        self.decision = self.config.decision
        self.bins = round(self.config.horizon / BIN)
        self.reset()

    def reset(self) -> None:
        self._memory: _Memory | None = None

    def forget(self, cities: Tensor) -> None:
        """Some cities start again, the others go on."""
        if self._memory is not None:
            blank = self._blank(torch.zeros_like(self._memory.passed))
            for f in fields(_Memory):
                state = getattr(self._memory, f.name).clone()
                state[cities] = getattr(blank, f.name)[cities]
                setattr(self._memory, f.name, state)

    @property
    def traffic(self) -> Tensor:
        """Traffic at the entries of each city in the last minutes ``[B, 1]``, 1 for the reference demand."""
        entry = self.streets.entry
        return (self._memory.inflow * entry).sum(-1, keepdim=True) / (self.streets.flow * entry).sum()

    def act(self, city: CityMap, reading: Reading) -> Tensor:
        options = self.propose(city, reading)
        return self.commit(city, reading, options, self.choose(city, reading, options))

    def propose(self, city: CityMap, reading: Reading) -> Options:
        """Takes the last reading into account and prices every schedule."""
        lanes = city.approaches[0]
        memory = self._remember(reading, lanes)
        arriving = self._forecast(memory, reading, lanes)
        green, order = self._schedules(city, reading, memory.clock)
        return Options(arriving, green, order, self._cost(city, reading, memory, arriving, green))

    def choose(self, city: CityMap, reading: Reading, options: Options) -> Tensor:
        """Number of the schedule of each junction, ``[B, S]``."""
        return options.handicap(self.config).argmin(-1)

    def commit(self, city: CityMap, reading: Reading, options: Options, choice: Tensor) -> Tensor:
        """Tells the neighbours what was chosen and returns the orders."""
        self._announce(city, reading, self._memory, options.arriving, _pick(options.green, choice))
        wish = reading.phase.clone()
        wish[:, city.signals] = options.order.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        self._memory.clock = self._memory.clock + self.config.decision
        return obey(wish, reading)

    # What was measured

    def _remember(self, reading: Reading, lanes: Tensor) -> _Memory:
        """Adds the last counts of the loops to the memory and moves the messages forward in time."""
        cfg = self.config
        passed = reading.passages[:, lanes][..., [0, -1]].float()
        if self._memory is None:
            self._memory = self._blank(passed)
            return self._memory
        m, shift = self._memory, round(cfg.decision / BIN)
        new = (passed - m.passed).clamp(min=0)
        m.passed = passed
        m.past = torch.cat([m.past[..., shift:], (new[..., :1] / shift).expand(-1, -1, shift)], -1)
        m.release, m.price, m.queue = (_advance(x, shift) for x in (m.release, m.price, m.queue))
        rate = cfg.decision / RECENT
        m.inflow = m.inflow + (new[..., 1] / cfg.decision - m.inflow) * rate
        m.outflow = m.outflow + (new[..., 0] / cfg.decision - m.outflow) * rate
        if cfg.adapt:
            m.share = self._turns(m)
        return m

    def _turns(self, m: _Memory) -> Tensor:
        """Turns that agree with the recent counts. Works or new habits send drivers elsewhere.

        A street that receives more than expected gets a larger share of every lane that leads to it.
        """
        s, few = self.streets, 0.01  # vehicles per second, below which counts say nothing
        up, down = s.links
        lanes = torch.zeros_like(m.inflow)
        expected = lanes.index_add(1, down, m.outflow[:, up] * s.share)
        share = s.share * ((m.inflow + few) / (expected + few)).clamp(0.1, 10)[:, down]
        usual, now = lanes[:1].index_add(1, up, s.share.expand(1, -1)), lanes.index_add(1, up, share)
        return share * (usual / now.clamp(min=1e-9))[:, up]

    def _blank(self, passed: Tensor) -> _Memory:
        cities, lanes, _ = passed.shape
        past, release, price, queue = passed.new_zeros(4, cities, lanes, self.bins)
        flow = self.streets.flow.expand(cities, -1).clone()
        share = self.streets.share.expand(cities, -1).clone()
        clock = passed.new_zeros(cities, 1)
        return _Memory(clock, passed, past, release, price, queue, flow, flow.clone(), share)

    def _forecast(self, m: _Memory, reading: Reading, lanes: Tensor) -> Tensor:
        """Vehicles that reach the stop line, or the queue, in each bin ``[B, N, H]``.

        The camera gives the first seconds. Then come the vehicles counted when they left the previous light,
        then those it announced. Drivers differ, so each platoon is spread around its expected time.
        """
        s = self.streets
        up, down = s.links
        coming = m.release
        if not self.config.announce:
            coming = m.inflow.unsqueeze(-1).expand_as(coming) * BIN
        known = _spread(torch.cat([m.past, coming], -1))
        when = (
            self.bins
            + torch.arange(self.bins, device=up.device)
            - ((s.travel[down] + self.config.crossing) / BIN).unsqueeze(-1)
        )
        low = when.floor().long().clamp(min=0)
        part = (when - low).clamp(0, 1)
        flows = known[:, up]
        moved = _at(flows, low) * (1 - part) + _at(flows, (low + 1).clamp(max=2 * self.bins - 1)) * part
        out = torch.zeros_like(m.release).index_add_(1, down, moved * m.share.unsqueeze(-1))
        out = out + (m.inflow * s.entry).unsqueeze(-1) * BIN
        bins = torch.arange(self.bins, device=up.device)
        inside = (s.seen.unsqueeze(-1) / BIN - bins).clamp(0, 1)
        moving = reading.moving[:, lanes] / SEEN
        return out * (1 - inside) + moving.unsqueeze(-1) * inside / inside.sum(-1, keepdim=True).clamp(min=1e-6)

    # What could be done

    def _schedules(self, city: CityMap, reading: Reading, clock: Tensor) -> tuple[Tensor, Tensor]:
        """Green of each phase ``[B, S, K, P, H]`` for each schedule, and the phase to ask for now ``[B, S, K]``.

        Schedule 0 is the plan. The others keep the phase for a while, serve the next one, then join the plan.
        """
        cfg, s, signals = self.config, self.streets, city.signals
        phase = reading.phase[:, signals]
        now = torch.arange(self.bins, device=phase.device) * BIN
        plan = s.wanted(clock + now + cfg.decision / 2 - BIN / 2).movedim(0, 1).unsqueeze(2)
        count = city.phase_mask[signals].sum(-1)
        first, then = (
            x.reshape(-1, 1)
            for x in torch.meshgrid(
                torch.tensor(cfg.first, device=now.device), torch.tensor(cfg.then, device=now.device), indexing="ij"
            )
        )
        other = ((phase + 1) % count)[..., None, None]
        goal = torch.where(now < first, phase[..., None, None], other)
        goal = torch.where(now < first + then, goal, plan)
        goal = torch.cat([plan, goal], 2)
        return self._lights(reading, signals, goal), goal[..., 0]

    def _lights(self, reading: Reading, signals: Tensor, goal: Tensor) -> Tensor:
        """Share of each bin when each phase is green, once minimum greens and clearance times are applied."""
        s, phases = self.streets, self.streets.min_green.shape[1]
        rows = torch.arange(len(signals), device=goal.device)[:, None]
        phase = reading.phase[:, signals].unsqueeze(-1).expand(goal.shape[:-1])
        timer = reading.phase_time[:, signals].unsqueeze(-1).expand(goal.shape[:-1])
        left = (reading.changing[:, signals].unsqueeze(-1) * 4.0).expand(goal.shape[:-1])
        out = []
        for h in range(goal.shape[-1]):
            leave = (left <= 0) & (goal[..., h] != phase) & (timer >= s.min_green[rows, phase])
            left = torch.where(leave, s.change[rows, phase, goal[..., h]] + self.config.lost, left)
            phase = torch.where(leave, goal[..., h], phase)
            timer = torch.where(leave, 0.0, timer)
            green = (1 - left / BIN).clamp(0, 1)
            left = (left - BIN).clamp(min=0)
            timer = timer + green * BIN
            out.append(torch.nn.functional.one_hot(phase, phases) * green.unsqueeze(-1))
        return torch.stack(out, -1)

    # What it would cost

    def _cost(self, city: CityMap, reading: Reading, m: _Memory, arriving: Tensor, green: Tensor) -> Tensor:
        """Price of each schedule ``[B, S, K, len(PARTS)]``, in seconds of waiting."""
        cfg, s = self.config, self.streets
        signal, slot = (city.signal_lanes >= 0).nonzero(as_tuple=True)
        lane = city.signal_lanes[signal, slot]  # only real lanes, one per row
        serves = city.serves_lane[city.signals][signal, :, slot]
        capacity = torch.einsum("bmkph,mp->hbmk", green[:, signal], serves) * cfg.saturation * BIN
        capacity = capacity * _by_bin(self._way(m)[:, lane])
        come, price = _by_bin(arriving[:, lane]), _by_bin(self._next_price(m)[:, lane]) * cfg.downstream
        queue = (reading.stopped[:, city.approaches[0]][:, lane] / SEEN).unsqueeze(-1)
        stop, room = (cfg.stop * s.speed[lane] ** 2).unsqueeze(-1), s.room[lane].unsqueeze(-1)
        waiting = stops = further = blocking = torch.zeros((), device=queue.device)
        for h in range(self.bins):
            before = queue
            leaving = torch.minimum(before + come[h], capacity[h])
            queue = before + come[h] - leaving
            stopped = come[h] - (leaving - before).clamp(min=0)
            waiting = waiting + BIN * queue
            stops = stops + stop * stopped
            further = further + price[h] * leaving
            blocking = blocking + cfg.blocking * BIN * (queue - room).clamp(min=0)
        # What is left will wait for another green.
        left = queue * (15.0 + price.mean(0)) + queue**2 / cfg.saturation
        lanes = torch.stack([waiting, stops, further, blocking, left], -1)
        cost = torch.zeros(*green.shape[:3], lanes.shape[-1], device=queue.device).index_add_(1, signal, lanes)
        return torch.cat([cost, cfg.walker * self._walkers(city, reading, green).unsqueeze(-1)], -1)

    def _walkers(self, city: CityMap, reading: Reading, green: Tensor) -> Tensor:
        """Seconds waited by pedestrians in each schedule, ``[B, S, K]``. Those who wait for long count more."""
        walks = city.walks[city.signals]
        signal, slot = (walks >= 0).nonzero(as_tuple=True)
        walk = walks[signal, slot]
        serves = city.serves_walk[city.signals][signal, :, slot]
        red = torch.einsum("bwkph,wp->hbwk", green[:, signal], serves) < 0.5
        waiting = reading.walkers[:, walk] * (1 + (reading.walk_wait[:, walk] / 45) ** 2)
        waiting, total = waiting.unsqueeze(-1), torch.zeros((), device=green.device)
        for h in range(self.bins):
            waiting = (waiting + self.config.walkers * BIN) * red[h]
            total = total + waiting
        return torch.zeros(*green.shape[:3], device=green.device).index_add_(1, signal, total * BIN)

    # What the neighbours say

    def _way(self, m: _Memory) -> Tensor:
        """Share of the vehicles of a lane that find room in the next street, ``[B, N, H]``."""
        up, down = self.streets.links
        full = 1 - ((self.streets.room[:, None] - m.queue) / 2).clamp(0, 1)
        return 1 - torch.zeros_like(full).index_add_(1, up, full[:, down] * m.share.unsqueeze(-1))

    def _next_price(self, m: _Memory) -> Tensor:
        """Cost, further on, of a vehicle released in each bin ``[B, N, H]``."""
        up, down = self.streets.links
        bins = torch.arange(self.bins, device=up.device)
        when = (bins + ((self.streets.travel[down] + self.config.crossing) / BIN).unsqueeze(-1)).round().long()
        price = _at(m.price[:, down], when.clamp(max=self.bins - 1))
        price = torch.where(when < self.bins, price, m.price[:, down].mean(-1, keepdim=True))
        return torch.zeros_like(m.price).index_add_(1, up, price * m.share.unsqueeze(-1))

    def _announce(self, city: CityMap, reading: Reading, m: _Memory, arriving: Tensor, green: Tensor) -> None:
        """Rolls the chosen schedule forward on every lane, and keeps the messages for the neighbours."""
        cfg, s = self.config, self.streets
        lanes, where = city.approaches[0], city.signal_lanes
        served = torch.einsum("bsph,spa->bsah", green, city.serves_lane[city.signals]) * cfg.saturation * BIN
        capacity = torch.full_like(arriving, cfg.minor * BIN)
        capacity[:, where[where >= 0]] = served[:, where >= 0]
        capacity = capacity * self._way(m)
        queue, leaving, queues = reading.stopped[:, lanes] / SEEN, [], []
        for h in range(self.bins):
            out = torch.minimum(queue + arriving[..., h], capacity[..., h])
            queue = queue + arriving[..., h] - out
            leaving.append(out)
            queues.append(queue)
        m.release, m.queue = torch.stack(leaving, -1), torch.stack(queues, -1)
        # An arrival leaves once the lights have let through everyone before it.
        done = capacity.cumsum(-1)
        rank = done + m.queue + (0.5 * cfg.saturation * BIN - capacity).clamp(min=0)
        exit_bin = torch.searchsorted(done.contiguous(), rank.contiguous())
        wait = (exit_bin - torch.arange(self.bins, device=done.device)).clamp(min=0) * BIN
        stops = torch.maximum(wait / 5, m.queue / 2).clamp(max=1)
        m.price = wait + cfg.stop * s.speed[:, None] ** 2 * stops


def _advance(values: Tensor, shift: int) -> Tensor:
    """Moves a forecast forward. The bins nobody forecast yet take its mean."""
    return torch.cat([values[..., shift:], values.mean(-1, keepdim=True).expand(*values.shape[:-1], shift)], -1)


def _spread(flows: Tensor) -> Tensor:
    """Spreads each bin over its neighbours, because drivers do not all go at the same speed."""
    padded = torch.nn.functional.pad(flows, (1, 1), mode="replicate")
    return 0.25 * padded[..., :-2] + 0.5 * flows + 0.25 * padded[..., 2:]


def _at(values: Tensor, index: Tensor) -> Tensor:
    """``values[B, E, T]`` at the instants ``index[E, H]`` of each link."""
    return values.gather(-1, index.expand(len(values), -1, -1))


def _by_bin(values: Tensor) -> Tensor:
    """``[B, M, H]`` as ``[H, B, M, 1]``, to walk through time over every schedule."""
    return values.permute(2, 0, 1).unsqueeze(-1).contiguous()


def _pick(green: Tensor, best: Tensor) -> Tensor:
    """Lights ``[B, S, P, H]`` of the chosen schedule."""
    index = best[..., None, None, None].expand(-1, -1, 1, *green.shape[-2:])
    return green.gather(2, index).squeeze(2)
