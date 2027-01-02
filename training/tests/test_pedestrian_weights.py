import pytest

from tempo_training.learning.rewards import weight_walk_cost


@pytest.mark.parametrize(
    ("a", "cars", "peds", "expected"),
    [
        (1, 100, 2, 1),
        (2.7, 100, 2, 2.7),
        (4, 1, 3, 4),
        ("dynamic", 10, 3, 2.5),
        ("dynamic", 1, 3, 1),
        ("dynamic", 200, 1, 5),
        ("dynamic", 3, 0, 1),
    ],
)
def test_local_cost(a, cars, peds, expected):
    streams = {"a": [-6.0, -1.0], "b": [-2.0, -3.0]}
    scale = int(peds > 0)
    frames = [{"a": 2 * scale, "b": 0}, {"a": 0, "b": 1.5 * scale}]
    reward = {
        "vehicles": {"requested": cars},
        "pedestrians": {
            "requested": peds,
            "system_s": 3 * scale,
            "extra_cost": 0.5 * scale,
        },
    }
    stats = weight_walk_cost(streams, frames, reward, a)
    assert stats["ped_multiplier"] == expected
    assert streams["a"] == pytest.approx([-6.0 - 2 * scale * (expected - 1), -1.0])
    assert streams["b"] == pytest.approx([-2.0, -3.0 - 1.5 * scale * (expected - 1)])
    assert stats["added_walk_cost"] == pytest.approx(scale * 3.5 * (expected - 1))


def test_incomplete_ledger():
    with pytest.raises(ValueError, match="ledger"):
        weight_walk_cost(
            {"a": [-1]},
            [{"a": 0}],
            {"pedestrians": {"requested": 1, "system_s": 1, "extra_cost": 0}},
            4,
        )


def test_walks_at_uncontrolled_crossings_remain_global():
    streams = {"a": [-3.0]}
    reward = {"pedestrians": {"requested": 2, "system_s": 3, "extra_cost": 0.5}}
    stats = weight_walk_cost(streams, [{"a": 2.0}], reward, 4, unassigned=1.5)
    assert streams == {"a": [-9.0]}
    assert stats["added_walk_cost"] == 6.0
