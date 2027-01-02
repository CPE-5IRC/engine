import json
from io import StringIO
from types import SimpleNamespace

import pytest
import torch

from tempo_training.experiments.pressure_report import metrics
from tempo_training.learning.ppo import episode
from tempo_training.models.baselines import Pressure


def test_teacher_controls_rollout_without_passing_neighbor_messages_to_student(
    monkeypatch,
):
    cfg = {"city": {"seed": 9}}
    row = {
        "mode": "rest",
        "service": None,
        "action_mask": [True, False, True, True],
        "services": [
            {"pending": True, "waiting_s": 0, "crossings": []} for _ in range(2)
        ],
        "lanes": [
            {"service": i, "outgoing": [i], "estimated_vehicles": 3 - i}
            for i in range(2)
        ],
        "neighbors": [{"road": 0, "kind": "downstream", "presence_10s": 1}],
    }
    packets = [
        {"agents": 1},
        {"t": 0, "rewards": [], "rows": {"x": row}},
        {
            "t": 1,
            "rewards": [-1000],
            "metrics": {
                "reward": {"truncated": False, "return": -1000},
                "collisions": 0,
                "teleports": 0,
            },
        },
    ]
    proc = SimpleNamespace(
        stdin=StringIO(), stdout=StringIO("\n".join(map(json.dumps, packets)))
    )

    def local(obs):
        assert not obs["neighbors"]
        return None, None, torch.tensor(obs["action_mask"])

    monkeypatch.setattr("tempo_training.learning.ppo.encode", local)
    samples, _ = episode(proc, None, cfg, "demo", teacher=Pressure(), demo_returns=True)
    request, choice = map(json.loads, proc.stdin.getvalue().splitlines())
    assert request["neighbors"] and not request["demo"]
    assert choice == {"x": 3}
    assert samples[0][1:] == (3, -1.0)
    with pytest.raises(ValueError):
        episode(proc, None, cfg, "train", teacher=Pressure())


def test_wait_metrics_differ_under_unequal_demand():
    row = {
        "valid": True,
        "reward": {
            "return": -100,
            "vehicles": {"requested": 9, "wait_s": 90, "max_wait_s": 10},
            "pedestrians": {"requested": 1, "wait_s": 30, "max_wait_s": 30},
        },
    }
    result = metrics([row])
    assert result["sum_s"] == 40
    assert result["pooled_s"] == 12
