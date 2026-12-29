"""The search on a small generated city: same plan once encoded, and credit that stays local."""

import torch
from tempo_engine.control.timetable import Timetable

from tempo_training.optimise import Search, Shape, improve, region, simulate, world
from tempo_training.scenario import Scenario

CITY = Scenario(grid={"rows": 1, "cols": 3}, vehicles=(300.0,))


def test_the_timetable_plays_the_plan_of_the_cabinet():
    env = world(CITY, 1)
    shape = Shape(env)
    offset, share = shape.encode(env, env.sim.network)
    greens = torch.tensor([sum(p.plan_green for p in j.phases) for j in env.sim.network.junctions])
    cycle = greens + shape.change.sum(-1) + env.sim.config.dt * shape.mask.sum(-1)
    plan = shape.decode(cycle[None], offset[None], share[None])
    own = simulate(env, None, 0, 1.0, 600).sum()
    ours = simulate(env, Timetable(plan), 0, 1.0, 600).sum()
    assert abs(ours / own - 1) < 0.15


def test_plans_always_leave_time_for_the_minimum_greens():
    shape = Shape(world(CITY, 1))
    n = len(shape.signals)
    plan = shape.decode(torch.full((5, n), 80.0), torch.zeros(5, n), 3 * torch.randn(5, *shape.mask.shape))
    windows = torch.diff(torch.cat([plan.start, plan.cycle.unsqueeze(-1)], -1).clamp(max=80.0), dim=-1)
    assert (windows >= shape.shortest - 1e-3)[shape.mask.expand_as(windows)].all()


def test_a_junction_answers_for_its_neighbours_only():
    assert region(world(CITY, 1)).tolist() == [[1, 1, 0], [1, 1, 1], [0, 1, 1]]


def test_the_search_keeps_the_cycle_and_moves_the_plans():
    env = world(CITY, 8)
    shape = Shape(env)
    start = tuple(x[0] for x in starting_plans_of(env, shape))
    cycle, offset, share = improve(
        env, shape, start, 1.0, Search(generations=2, candidates=4, days=2, seconds=120), log=lambda *a, **k: None
    )
    assert cycle.equal(start[0]) and not offset.equal(start[1]) and share.isfinite().all()


def starting_plans_of(env, shape):
    offset, share = shape.encode(env, env.sim.network)
    return torch.full((1, len(offset)), 80.0), offset[None], share[None]
