"""Timetables on one junction with two phases: the clock and the reflexes."""

import torch
from test_control import city, reading  # noqa: F401

from tempo_engine.control.timetable import AssistedTimetable, Plan, Reflexes, Timetable


def plan(second: float, cycle: float = 60.0) -> Plan:
    """Phase 1 is asked ``second`` seconds after phase 0, at both junctions."""
    return Plan(
        torch.full((1, 2), cycle), torch.zeros(1, 2), torch.tensor([[[0.0, second, torch.inf], [0.0, second, 50.0]]])
    )


def at(controller, clock: float):
    controller.clock = clock
    return controller


def test_the_timetable_repeats_every_cycle(city):  # noqa: F811
    asked = [at(Timetable(plan(30)), t).act(city, reading()).tolist() for t in (0, 29, 30, 55, 60, 91)]
    assert asked == [[[0, 0]], [[0, 0]], [[1, 1]], [[1, 2]], [[0, 0]], [[1, 1]]]


def test_a_green_nobody_uses_ends_early_only_for_someone(city):  # noqa: F811
    controller = AssistedTimetable(plan(30), Reflexes(early=10))
    waiting = reading(stopped=torch.tensor([[0.0, 2, 0, 0, 0, 0]]))
    assert at(controller, 25).act(city, waiting)[0, 0] == 1
    assert at(controller, 15).act(city, waiting)[0, 0] == 0
    assert at(controller, 25).act(city, reading())[0, 0] == 0


def test_a_green_brought_forward_is_kept(city):  # noqa: F811
    controller = AssistedTimetable(plan(30), Reflexes(early=10))
    assert at(controller, 25).act(city, reading(phase=torch.tensor([[1, 0]])))[0, 0] == 1


def test_the_end_of_a_platoon_passes_but_not_more(city):  # noqa: F811
    controller = AssistedTimetable(plan(30), Reflexes(late=6))
    queue = torch.tensor([[1.0, 1, 0, 0, 0, 0]])
    assert [at(controller, t).act(city, reading(stopped=queue))[0, 0].item() for t in (33, 37)] == [0, 1]
