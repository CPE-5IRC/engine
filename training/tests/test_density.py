from tempo_training.evaluation.metrics import rank
from tempo_training.experiments.density_report import paired
from tempo_training.experiments.density_trial import level
from tempo_training.learning.curriculum import metro


def test_density_from_planned_demand():
    for factor in (1, 1.5, 2.2):
        for size in (3, 5, 7):
            case = metro(45, size, size + 1, 0, factor, 180, 0.55)
            assert level(case) == str(factor)
    assert level({"city": {"topology": "crossing"}}) == "1.5"


def test_selection():
    eligible = {"vehicles": 42, "p99": 60, "maximum": 80}
    assert rank(eligible) < rank({"vehicles": 40, "p99": 61, "maximum": 79})
    assert rank(eligible) < rank({"vehicles": 40, "p99": 59, "maximum": 81})
    assert rank(eligible) < rank({"vehicles": 43, "p99": 55, "maximum": 70})


def test_pairing_keeps_repeated_cities_together():
    def case(seed, t):
        return {
            "config": {"city": {"seed": seed}},
            "valid": True,
            "reward": {
                "vehicles": {"requested": 1, "wait_s": t},
                "pedestrians": {"requested": 0},
            },
        }

    result = paired(
        [case(1, 10), case(1, 20), case(2, 30)], [case(1, 20), case(1, 20), case(2, 25)]
    )
    assert result["cities"] == 2 and result["wins"] == 1
    assert result["low"] == -25 and round(result["high"]) == 20
