import pytest
import torch

from tempo_training.experiments.selection import choose
from tempo_training.models.policy import Policy
from tempo_training.models.regional_policy import RegionalPolicy, RegionLayout


def test_budget_from_validation():
    seeds = [str(i) for i in range(18)]
    ref = {"cost": 100, "vehicles": 30, "pedestrians": 10}
    history = {}
    for step in (48, 96, 144):
        data = {
            s: {
                "cost": 80
                if (step == 48 and s == "0") or (step == 96 and s != "0")
                else 90,
                "vehicles": 20,
                "pedestrians": 12 if step == 144 else 10,
            }
            for s in seeds
        }
        history[step] = {
            "common": seeds,
            "reference": ref,
            "scores": {"local": data},
            "stats": {
                "local": {
                    "feasible": 0 if step == 144 else 18,
                    "cost": sum(r["cost"] for r in data.values()) / 18,
                    "over60": 0,
                }
            },
        }
    result = choose(history)
    assert result["mean_episodes"] == pytest.approx((192 + 17 * 384) / 18)
    assert result["budget_episodes"] == 448
    assert choose({s: history[s] for s in (48, 96)})["budget_episodes"] == 384


def obs(mask):
    return {
        "services": [
            {
                "pending": True,
                "waiting_s": 10,
                "red_remaining_s": 0,
                "since_green_s": None,
                "crossings": [],
            }
        ],
        "action_mask": mask,
        "service": None,
        "lanes": [
            {
                "service": 0,
                "incoming": 0,
                "outgoing": [0],
                "stop_present": True,
                "upstream_present": False,
                "estimated_vehicles": 2,
                "entries_10s": 1,
                "exits_10s": 0,
                "presence_10s": 0.1,
            }
        ],
        "mode": "rest",
        "elapsed_s": 0,
        "window_s": 5,
        "lengths_m": [90],
    }


@pytest.mark.parametrize("attention", [False, True])
def test_joint_masks_and_gradient(attention):
    meta = {
        "adjacent": {"a": ["b"], "b": ["a"], "c": []},
        "roads": {
            "a": {"up": ["b"], "down": ["b"]},
            "b": {"up": ["a"], "down": ["a"]},
            "c": {"up": [None], "down": [None]},
        },
    }
    layout = RegionLayout(meta, 19)
    rows = {"a": obs([True, False, True]), "c": obs([False, False, True])}
    keys, states = layout.encode(rows, {"b": obs([False, True, False])})
    assert len(keys) == 2
    policy = RegionalPolicy(Policy(), attention)
    dist, v = policy(states)
    assert v.shape == (2,)
    assert dist.mode.shape == (2, 4)
    labels = layout.labels(keys, {"a": 2, "c": 2})
    assert layout.unpack(keys, labels, rows) == {"a": 2, "c": 2}
    assert layout.unpack(keys, dist.mode.tolist(), rows)["c"] == 2
    assert layout.returns({"a": [-2, -1], "b": [0, -3], "c": [-4, -2]}) == {
        0: [-1, -2],
        1: [-4, -2],
    }
    lp = dist.log_prob(torch.tensor(labels))
    assert lp[1] == 0 and lp[0].isfinite()
    (-lp.mean() + v.square().mean()).backward()
    assert policy.message.weight.grad.abs().sum() > 0
    assert all(
        torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None
    )
