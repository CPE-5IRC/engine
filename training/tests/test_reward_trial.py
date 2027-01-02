import pytest

from tempo_training.experiments.reward_trial import tests as scenarios
from tempo_training.learning.ppo import episode


def test_paired_traffic():
    rows = scenarios()
    assert len(rows) == 36
    for i in range(12):
        cases = rows[i::12]
        assert all(c["city"] == cases[0]["city"] for c in cases)
        assert len({c["traffic"]["seed"] for c in cases}) == 1
        assert len({c["traffic"]["pedestrians_per_hour"] for c in cases}) == 3


def test_alternative_costs_never_used_for_evaluation():
    for objective in ("pedestrian", "long_wait"):
        with pytest.raises(ValueError):
            episode(None, None, {}, "evaluation", objective=objective)
