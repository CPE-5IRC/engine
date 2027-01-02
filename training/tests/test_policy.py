import json
from io import StringIO
from types import SimpleNamespace

import pytest
import torch

from tempo_training.learning.critic import fit_value, mse
from tempo_training.learning.ppo import (
    EPOCHS,
    GAMMA,
    TRACE,
    discounted_returns,
    episode,
    optimize,
    transitions,
)
from tempo_training.models.policy import Policy


def state(n):
    return torch.randn(n, 18), torch.randn(7), torch.tensor([True, False] + [True] * n)


def test_demo_targets_include_locked_seconds_and_terminal():
    targets = discounted_returns([100, -2, -4, -6], 2)
    assert targets[1:] == pytest.approx(
        [-1 - 2 * GAMMA - 3 * GAMMA**2, -2 - 3 * GAMMA, -3]
    )


@pytest.mark.parametrize("truncated", [True, False])
def test_demo_aligns_agents_by_second(monkeypatch, truncated):
    monkeypatch.setattr("tempo_training.learning.ppo.encode", lambda _: state(2))
    packets = [
        {"agents": 2},
        {
            "t": 0,
            "rows": {"a": {}, "b": {}},
            "teacher": {"a": 0, "b": 2},
            "rewards": [],
        },
        {"t": 2, "rows": {"b": {}}, "teacher": {"b": 0}, "rewards": [-2000, 0]},
        {
            "t": 3,
            "rewards": [-4000],
            "metrics": {
                "collisions": 0,
                "teleports": 0,
                "reward": {"truncated": truncated, "return": -6000},
            },
        },
    ]
    proc = SimpleNamespace(
        stdin=StringIO(), stdout=StringIO("\n".join(map(json.dumps, packets)))
    )
    samples, _ = episode(proc, None, {"city": {"seed": 7}}, "demo", demo_returns=True)
    expected = [] if truncated else [-1 - 2 * GAMMA**2] * 2 + [-2]
    assert [s[2] for s in samples] == pytest.approx(expected)


def test_critic_warmup_preserves_actor():
    torch.manual_seed(301)
    model = Policy()
    states = [state(2), state(4)]
    examples = [(s, 0, -1.0) for s in states]
    original = model(states)[0].probs.detach()
    before = mse(model, examples)
    fit_value(model, examples)
    assert mse(model, examples) < before
    assert torch.equal(original, model(states)[0].probs)


def test_mask_and_padding():
    model = Policy()
    small = state(2)
    alone, v = model([small])
    mixed, values = model([small, state(5)])
    torch.testing.assert_close(alone.probs[0], mixed.probs[0, :4])
    torch.testing.assert_close(v[0], values[0])
    assert not mixed.probs[0, 4:].any()
    assert not mixed.probs[:, 1].any()
    with pytest.raises(ValueError):
        model([(*small[:2], torch.zeros(4, dtype=torch.bool))])


def test_permutation_and_independent_choices():
    model = Policy()
    rows, ctx, mask = state(3)
    mask[3] = False
    a, v = model([(rows, ctx, mask)])
    b, w = model([(rows[[2, 0, 1]], ctx, mask[[0, 1, 4, 2, 3]])])
    torch.testing.assert_close(a.probs[:, [0, 1, 4, 2, 3]], b.probs)
    torch.testing.assert_close(v, w)


@pytest.mark.parametrize("trace", [0.0, 0.97, 0.99, 1.0])
def test_per_second_trace_only_changes_carry(trace):
    track = [(0, None, 0, 0.0, 0.0), (5, None, 0, 0.0, 0.0)]
    samples = transitions(track, [0] * 5 + [3], 1, trace=trace)
    assert samples[0][-2] == 3
    assert samples[1][-2] == pytest.approx(3 * (GAMMA * trace) ** 5)
    assert TRACE == 0.97
    with pytest.raises(ValueError):
        transitions(track, [0] * 6, 1, trace=1.1)


def test_variable_step_advantage_and_terminal_reward():
    data = transitions(
        [(1, None, 0, 0.0, 1.0), (4, None, 1, 0.0, 2.0)], [500, 1, 2, 3, 4, 5], 1
    )
    last = 4 + 5 * GAMMA - 2
    first = (
        1 + 2 * GAMMA + 3 * GAMMA**2 + 2 * GAMMA**3 - 1 + (GAMMA * TRACE) ** 3 * last
    )
    assert data[0][-2:] == pytest.approx((last, last + 2))
    assert data[1][-2:] == pytest.approx((first, first + 1))


def test_update_changes_parameters():
    model = Policy()
    before = model.special.weight.detach().clone()
    samples = []
    with torch.no_grad():
        for i in range(8):
            obs = state(i % 3 + 2)
            dist, _ = model([obs])
            samples.append((obs, 0, dist.logits[0, 0].item(), float(i), float(i)))
    optimize(model, torch.optim.Adam(model.parameters()), samples)
    assert not torch.equal(before, model.special.weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("target,epochs", [(None, EPOCHS), (1e-10, 1), (100.0, EPOCHS)])
def test_kl_stopping_on_masked_actions(target, epochs):
    torch.manual_seed(72)
    model = Policy()
    states = [state(i) for i in (2, 4, 3, 2)]
    with torch.no_grad():
        old = model(states)[0]
    samples = [
        (s, 0, old.logits[i, 0].item(), float(i), float(i))
        for i, s in enumerate(states)
    ]
    stats = optimize(
        model,
        torch.optim.Adam(model.parameters()),
        samples,
        target_kl=target,
        log_kl=True,
    )
    assert len(stats["kl_by_epoch"]) == epochs
    assert stats["early_stop"] == (epochs < EPOCHS)
    new = model(states)[0]
    allowed = old.probs > 0
    expected = (
        old.probs[allowed] * (old.logits[allowed] - new.logits[allowed])
    ).sum() / len(states)
    assert stats["kl_by_epoch"][-1] == pytest.approx(expected.item(), abs=1e-7)


def test_imitation_learns_target_without_training_value_head():
    from tempo_training.learning.demonstrations import imitate

    torch.manual_seed(101)
    model = Policy()
    obs = state(3)
    before = model([obs])[0].probs[0, 2].item()
    critic = model.value[-1].weight.detach().clone()
    imitate(model, [(obs, 2)] * 8, epochs=4)
    assert model([obs])[0].probs[0, 2].item() > before
    torch.testing.assert_close(critic, model.value[-1].weight)
