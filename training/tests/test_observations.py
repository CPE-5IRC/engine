import pytest
import torch

from tempo_training.experiments.discrete_trial import SAC
from tempo_training.experiments.observation_trial import build
from tempo_training.learning.ppo import GAMMA


def test_sac_locked_and_terminal():
    track = [(0, "a", 2, 0, 0), (2, "b", 0, 0, 0)]
    end, first = SAC.transitions(track, [-1, -2, -3], 1)
    assert end[-1] == 0
    assert first[2] == pytest.approx(-1 - 2 * GAMMA)
    assert first[3:] == ("b", GAMMA**2)


@pytest.mark.parametrize("arm", ["gru", "lanes", "history"])
def test_causal_and_masked(monkeypatch, arm):
    def fake(obs):
        return (
            torch.full((obs["n"], 18), float(obs["t"])),
            torch.zeros(7),
            torch.tensor([True, False] + [True] * obs["n"]),
        )

    monkeypatch.setattr("tempo_training.experiments.observation_trial.encode", fake)
    policy = build(arm)
    past = []

    def at(t, n, h):
        return policy.temporal({"n": n, "t": t, "lanes": []}, t, h)

    for t in (0, 10, 20, 25):
        at(t, 2, past)
    s = at(31, 2, past)
    if arm == "history":
        assert s[3][0, [0, 19]].tolist() == [20, 10]
    if arm == "gru":
        assert s[3][:, 0, 0].tolist() == [10, 20, 25, 31]
    dist, _ = policy([s, at(0, 1, [])])
    assert dist.probs[1, -1] == 0
    assert not dist.probs[:, 1].any()
