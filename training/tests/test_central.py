import copy

import pytest
import torch

from tempo_training.learning.ppo import GAMMA
from tempo_training.models.baselines import DoubleDQN, Pressure, learn
from tempo_training.models.policy import MAPPOPolicy, Policy


def observation():
    return (torch.randn(2, 18), torch.randn(7), torch.tensor([True, False, True, True]))


def test_central_critic_never_changes_actor_inputs():
    torch.manual_seed(21)
    local = Policy()
    torch.manual_seed(21)
    central = MAPPOPolicy()
    state = observation()
    global_state = torch.randn(17, requires_grad=True)
    dist, initial = central([(*state, global_state)])
    torch.testing.assert_close(local([state])[1], initial)
    with torch.no_grad():
        central.network_value[-1].weight.fill_(0.1)
    dist, value = central([(*state, global_state)])
    torch.testing.assert_close(dist.probs, local([state])[0].probs, rtol=0, atol=0)
    assert (
        torch.autograd.grad(dist.probs.sum(), global_state, allow_unused=True)[0]
        is None
    )
    assert torch.autograd.grad(value.sum(), global_state)[0].abs().sum() > 0
    torch.testing.assert_close(central([state])[0].probs, dist.probs)


def test_double_dqn_delayed_bootstrap_and_terminal():
    a, b = observation(), observation()
    model = DoubleDQN()
    target = copy.deepcopy(model)
    transitions = list(
        model.transitions([(0, a, 0, 0, 0), (2, b, 2, 0, 0)], [-2, -4, -6], 2)
    )
    assert transitions[0][4] is None
    assert transitions[0][2] == -3
    assert transitions[1][4] is b
    assert transitions[1][2:4] == pytest.approx((-1 - 2 * GAMMA, GAMMA**2))
    model.epsilon = 1
    assert model([a])[0].probs[0, 1] == 0
    loss = learn(model, target, torch.optim.Adam(model.parameters()), transitions)
    assert loss > 0
    assert all(p.grad is None for p in target.parameters())


def test_pressure_downstream_and_urgent_calls():
    obs = {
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
    assert Pressure.choose(obs) == 3
    obs["services"][0]["waiting_s"] = 45
    assert Pressure.choose(obs) == 2
    obs["action_mask"][2] = False
    assert Pressure.choose(obs) == 3
