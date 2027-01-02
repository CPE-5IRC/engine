import pytest

from tempo_training.experiments.lagrange import measurements, update
from tempo_training.experiments.lagrange_campaign import (
    feasible,
    ranking,
)


def row(n, wait):
    return {
        "valid": True,
        "config": {},
        "reward": {
            "vehicles": {"requested": 3},
            "pedestrians": {"requested": n, "wait_s": wait},
        },
    }


def test_pooled_dual():
    refs = [measurements(row(1, 10)), measurements(row(9, 90))]
    assert update(1, 0.1, [row(1, 0), row(9, 101)], refs)["next_multiplier"] == 1
    assert update(1, 0.1, [row(1, 0), row(9, 111)], refs)[
        "next_multiplier"
    ] == pytest.approx(1.1)
    assert update(0.1, 0.1, [row(1, 0), row(9, 0)], refs)["next_multiplier"] == 0
    with pytest.raises(ValueError):
        update(0, 0.1, [row(1, 0), row(8, 101)], refs)


def test_promote_feasible_first():
    ref = {"vehicles": 40, "cost": 100, "pedestrians": 20}
    good = {"vehicles": 39, "cost": 99, "pedestrians": 20.2}
    assert feasible(good, ref)
    for key in ("cost", "vehicles", "pedestrians"):
        bad = {**good, "cost": 70, key: ref[key] * 1.02}
        assert ranking(good, ref) < ranking(bad, ref)
