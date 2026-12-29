from dataclasses import replace

import pytest
import torch

from tempo_engine.control import CityMap, Reading
from tempo_engine.control.planner import BIN, PlanMap, Planner, PlannerConfig
from tempo_engine.control.timetable import Plan

FAR = 6  # bins from the first light to the second one


@pytest.fixture
def city() -> CityMap:
    """Two lights in a row on a main street (lanes 0 then 1), each crossed by a side street (lanes 2 and 3)."""
    return CityMap(
        lanes=torch.tensor([[0, 2], [1, 3]]),
        walks=torch.tensor([[-1], [-1]]),
        after=torch.tensor([[[1], [-1]], [[-1], [-1]]]),
        serves_lane=torch.eye(2).expand(2, 2, 2).clone(),
        serves_walk=torch.zeros(2, 2, 1),
        phase_mask=torch.ones(2, 2, dtype=torch.bool),
        neighbours=torch.tensor([[0, 1]]),
    )


@pytest.fixture
def streets() -> PlanMap:
    """The plan gives 45 s to each phase, at the same time everywhere. Lanes are in the order 0, 2, 1, 3."""
    travel = torch.tensor([5.0, 5.0, FAR * BIN, 5.0])
    return PlanMap(
        travel=travel,
        seen=torch.full((4,), 5.0),
        speed=torch.full((4,), 13.9),
        room=torch.full((4,), 20.0),
        entry=torch.tensor([True, True, False, True]),
        links=torch.tensor([[0], [2]]),
        share=torch.ones(1),
        flow=torch.zeros(4),
        change=torch.full((2, 2, 2), 5.0),
        min_green=torch.full((2, 2), 6.0),
        plan=torch.arange(2).repeat_interleave(90).expand(2, -1),
        step=0.5,
    )


def reading(stopped: list[float], phase: tuple[int, int] = (0, 0)) -> Reading:
    empty = torch.zeros(1, 4)
    return Reading(
        stopped=torch.tensor([stopped]),
        moving=empty,
        next_arrival=torch.full((1, 4), 1e6),
        fastest=empty,
        passages=torch.zeros(1, 4, 3, dtype=torch.int32),
        age=empty,
        walkers=torch.zeros(1, 1),
        walk_wait=torch.zeros(1, 1),
        phase=torch.tensor([phase]),
        phase_time=torch.full((1, 2), 10.0),
        changing=torch.zeros(1, 2, dtype=torch.bool),
        allowed=torch.ones(1, 2, 2, dtype=torch.bool),
    )


def test_an_empty_city_follows_its_plan(city, streets):
    planner = Planner(streets)
    orders = [planner.act(city, reading([0, 0, 0, 0]))[0].tolist() for _ in range(18)]
    assert orders == [[0, 0]] * 9 + [[1, 1]] * 9


def test_a_queue_is_served_before_its_turn(city, streets):
    assert Planner(streets).act(city, reading([0, 0, 8, 0])).tolist() == [[1, 0]]
    prudent = PlannerConfig(least=1e6)
    assert Planner(streets, prudent).act(city, reading([0, 0, 8, 0])).tolist() == [[0, 0]]


def test_a_release_is_announced_before_any_sensor_sees_it(city, streets):
    planner = Planner(streets)
    queue = reading([8, 0, 0, 0])
    planner.act(city, queue)
    lanes = city.approaches[0]
    coming = planner._forecast(planner._memory, queue, lanes)[0, 2]
    assert coming[: FAR - 1].sum() == 0
    assert coming.sum().item() == pytest.approx(8 / 0.92, rel=0.05)


def test_the_price_of_an_arrival_is_higher_at_red(city, streets):
    planner = Planner(streets, PlannerConfig(least=1e6))
    planner.act(city, reading([0, 0, 0, 0]))
    price = planner._memory.price[0, 2]
    assert price[2] == 0  # green
    assert price[20] > 20  # red since 5 s, for 45 s


def test_the_controller_forgets_the_past(city, streets):
    planner = Planner(streets)
    first = planner.act(city, reading([3, 0, 5, 0]))
    planner.act(city, reading([9, 9, 9, 9]))
    planner.reset()
    assert torch.equal(planner.act(city, reading([3, 0, 5, 0])), first)


def test_the_plan_is_read_at_the_right_time(streets):
    assert streets.wanted(torch.tensor([0.0, 44.5, 45.0, 90.0])).tolist() == [[0, 0, 1, 0]] * 2
    assert replace(streets, step=1.0).wanted(torch.tensor([89.0]))[0, 0] == 0


def test_the_planner_can_follow_another_plan(city, streets):
    second = torch.tensor([[[0.0, 20.0], [0.0, 30.0]]])
    plan = Plan(torch.tensor([[40.0, 80.0]]), torch.zeros(1, 2), second)  # the first light runs twice per cycle
    wanted = streets.following(plan, city.signals).wanted(torch.tensor([0.0, 25.0, 45.0, 65.0, 85.0]))
    assert wanted.tolist() == [[0, 1, 0, 1, 0], [0, 0, 1, 1, 0]]


def test_turns_follow_the_counts(streets):
    """Lane 0 leads to lanes 1 and 2, half and half on past days. Today the street of lane 2 is closed."""
    fork = replace(streets, links=torch.tensor([[0, 0], [1, 2]]), share=torch.tensor([0.5, 0.5]))
    planner = Planner(fork)
    memory = planner._blank(torch.zeros(1, 4, 2))
    memory.outflow, memory.inflow = torch.tensor([[0.2, 0, 0, 0]]), torch.tensor([[0.2, 0.2, 0.0, 0]])
    left, closed = planner._turns(memory)[0].tolist()
    assert left > 0.9 and closed < 0.1 and left + closed == pytest.approx(1)
    memory.inflow = torch.tensor([[0.2, 0.1, 0.1, 0]])
    assert planner._turns(memory)[0].tolist() == pytest.approx([0.5, 0.5])
