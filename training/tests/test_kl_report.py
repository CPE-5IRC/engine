import pytest

from tempo_training.experiments.kl_report import paired_costs


def test_paired_resampling_keeps_seed_pairs():
    result = paired_costs([1, 10, 100], [0.9, 9, 90])
    assert result["seed_bootstrap_95_pct"] == pytest.approx([-10, -10])
    assert result["wins"] == 3
    assert result["cost_change_pct"] == pytest.approx(-10)


def test_weighted_change_and_seed_wins_are_separate():
    result = paired_costs([100, 10, 10], [80, 11, 11])
    assert result["wins"] == 1
    assert result["cost_change_pct"] == pytest.approx(-15)
    assert result["seed_bootstrap_95_pct"][1] > 0
    with pytest.raises(ValueError):
        paired_costs([1, 2], [1])
