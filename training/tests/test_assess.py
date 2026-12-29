import numpy as np

from tempo_training.assess import gap, groups, kept_days
from tempo_training.scenario import load
from tempo_training.situations import Calendar, Day, closable


def test_the_gap_is_measured_day_by_day():
    reference = np.random.default_rng(1).uniform(50, 400, 60)
    mean, low, high = gap(reference * 0.9, reference)
    assert np.allclose([mean, low, high], -10)
    mean, low, high = gap(np.random.default_rng(2).permutation(reference), reference)
    assert low < 0 < high


def test_days_are_sorted_by_kind():
    days = [Day(i, scale=s, closed=c) for i, (s, c) in enumerate([(0.5, None), (0.6, "a"), (0.9, "a"), (1.0, None)])]
    kinds = groups(days, (0.5, 1.0001))
    assert kinds["light traffic"].tolist() == [True, True, False, False]
    assert kinds["closed street"].tolist() == [False, True, True, False]


def test_the_test_closes_other_streets_than_training():
    scenario, _ = load("configs/lyon6_changes.toml")
    sim = scenario.environment(1, "cpu").sim
    roads = closable(sim.compiled, sim.demand, scenario.situations.closed_flow)
    training = Calendar(scenario.situations, scenario.demand_range, roads).draw(list(range(300)))
    kept = {d.closed for d in kept_days(scenario, 300, 5)} - {None}
    assert kept and not kept & {d.closed for d in training}
