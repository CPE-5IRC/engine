"""Verify the shipped weights and the scenario splits without running SUMO."""

import pytest
import torch

from tempo_training.evaluation.compare import scenarios
from tempo_training.learning.campaign import build, setup
from tempo_training.paths import ROOT, read


@pytest.mark.parametrize(
    "file", sorted((ROOT / "models").glob("*.pt")), ids=lambda p: p.stem
)
def test_inference_weights(file):
    state = torch.load(file, map_location="cpu", weights_only=True)
    assert set(state) == {"model", "seed", "episodes", "arm"}
    assert file.stem.endswith(f"-{state['episodes']}")
    model = build(state["arm"], state["seed"])
    model.load_state_dict(state["model"], strict=True)


def test_paired_protocol(tmp_path):
    setup(208101, tmp_path, 800)
    data = read(tmp_path / "plan.json")
    assert (
        len(data["demo"]) + sum(map(len, data["training"])) == len(data["gps"]) == 800
    )
    ids = {
        c["city"]["seed"] for batch in [data["demo"], *data["training"]] for c in batch
    }
    for group, n in (("validation", 6), ("test", 15), ("fresh", 15)):
        rows = scenarios(group)
        cities = {c["city"]["seed"] for c, _ in rows}
        assert len(cities) == n and not (ids & cities)
        ids.update(cities)
        if n == 15:
            assert len(rows) == 45
            for i in range(15):
                assert len({p for _, p in rows[i::15]}) == 1
                assert (
                    len({c["traffic"]["vehicles_per_hour"] for c, _ in rows[i::15]})
                    == 3
                )
