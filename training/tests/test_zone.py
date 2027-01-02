import pytest

ARMS = {"local": (1, 0, 0), "mixed": (0.6, 0.3, 0.1)}
from tempo_training.learning.rewards import zone_returns


def test_attribution():
    neighbors = {"a": ["b", "c"], "b": ["a"], "c": ["a"]}
    local = [{"a": -12, "b": -3, "c": 0}]
    mixed = zone_returns([-15], local, neighbors, ARMS["mixed"])
    assert mixed["a"] == pytest.approx([-12 * 0.6 - 1.5 * 0.3 - 0.5])
    assert mixed["c"] == pytest.approx([-12 * 0.3 - 0.5])
    assert zone_returns([-15], local, neighbors, (0, 0, 1)) == {
        k: [-5] for k in neighbors
    }
    assert zone_returns([-15], local, neighbors, ARMS["local"])["b"] == [-3]


def test_isolated_and_inconsistent():
    assert zone_returns([-2], [{"x": -2}], {"x": []}, ARMS["mixed"])[
        "x"
    ] == pytest.approx([-2])
    with pytest.raises(ValueError):
        zone_returns([-5], [{"x": -2}], {"x": []}, ARMS["mixed"])
    with pytest.raises(ValueError):
        zone_returns([-2], [], {"x": []}, ARMS["mixed"])
