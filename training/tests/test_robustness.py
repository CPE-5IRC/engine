from tempo_training.evaluation.robustness import feasible, rank, suite
from tempo_training.experiments.corridor_probe import cases


def test_absolute_margin_and_strict_auto_and_cost():
    ref = {"vehicles": 38, "cost": 120, "pedestrians": 15}
    good = {"vehicles": 37, "cost": 119, "pedestrians": 16}
    assert feasible(good, ref)
    for k, v in (("cost", 120), ("vehicles", 38), ("pedestrians", 16.001)):
        bad = {**good, k: v}
        assert not feasible(bad, ref)
        assert rank(good, ref) < rank(bad, ref)


def test_layouts_and_demand_pairs():
    full, control = suite(), cases()
    assert len(full) == 48 and len(control) == 24
    layouts = {c["city"]["seed"] for c in full}
    assert len(layouts) == 12
    assert layouts.isdisjoint(c["city"]["seed"] for c in control)
    for group in (full, control):
        for a, b in zip(group[::2], group[1::2], strict=True):
            assert a["city"] == b["city"]
            assert a["traffic"]["pedestrians_per_hour"] == 150
            assert b["traffic"] == {**a["traffic"], "pedestrians_per_hour": 750}
