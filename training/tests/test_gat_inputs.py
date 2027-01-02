"""Load accounting and reproducibility checks for the three equal-budget agents."""

import torch

from tempo_training.learning.curriculum import ARMS, CHECKS, SEED, make, plan
from tempo_training.models.graph_policy import GraphPolicy
from tempo_training.models.policy import Policy


def test_disjoint_cities_and_budget():
    cfg = plan()
    assert len(cfg["demo"]) == 16
    assert len(cfg["training"]) == 196 and all(
        len(batch) == 4 for batch in cfg["training"]
    )
    assert CHECKS[-1] == 800
    assert len({c["city"]["seed"] for c in cfg["validation"]}) == 6
    assert len(cfg["test"]) == 27
    assert all(
        [c["city"] for c in cfg["test"][p : p + 9]]
        == [c["city"] for c in cfg["test"][:9]]
        for p in (9, 18)
    )


def test_same_start_and_no_privileged_information_for_loops():
    torch.manual_seed(SEED)
    native = GraphPolicy(Policy(), True)
    base = torch.rand(3, 18)
    context = torch.rand(7)
    mask = torch.tensor([True, False, True, True, True])
    edges = (torch.tensor([0, 2]), torch.rand(2, 10))
    expected = native([(base, context, mask, edges)])[0].probs
    for i, arm in enumerate(ARMS):
        model = make()
        inputs = torch.rand(3, 6)
        inputs[:, 3 * i :] = 0
        actual = model([(torch.cat([base, inputs], 1), context, mask, edges)])[0].probs
        torch.testing.assert_close(actual, expected)
