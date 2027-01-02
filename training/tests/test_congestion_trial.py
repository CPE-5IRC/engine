import pytest

from tempo_training.learning.ppo import shape_congestion, zone_returns


def test_outside_and_factorial():
    for weights, cost in [((0, 0), 3), ((1, 0), 3.5), ((0, 1), 4), ((1, 1), 4.5)]:
        stream = zone_returns([-10], [{"k": -3}], {"k": []}, (1, 0, 0), [-7])
        shape_congestion(stream, [{"k": [0.5, 1]}], weights)
        assert stream["k"] == [-cost]
    with pytest.raises(ValueError):
        zone_returns([-10], [{"k": -3}], {"k": []}, (1, 0, 0), [-6])
