import random

import torch

from tempo_training.experiments.a2c_trial import update
from tempo_training.learning.critic import imitation_loss
from tempo_training.models.graph_policy import GraphPolicy, edges
from tempo_training.models.policy import Policy


def test_decay_has_no_final_imitation():
    model = Policy()
    state = (torch.zeros(1, 18), torch.zeros(7), torch.tensor([True, False, True]))
    samples = [(state, 2, 0.0)]
    rng = random.Random(1)
    first = imitation_loss(samples, rng, 1, 3)(model)
    middle = imitation_loss(samples, rng, 2, 3)(model)
    torch.testing.assert_close(first, 2 * middle)
    assert first.item() > 0
    assert imitation_loss(samples, rng, 3, 3) is None


def test_only_incident_and_available_neighbors():
    msg = {
        "kind": "release",
        "age_s": 0,
        "road": 1,
        "movement": "green",
        "dedicated_exits_10s": 0,
        "shared_exits_10s": 2,
        "departures_10s": None,
        "presence_10s": None,
    }
    obs = {
        "services": [{}, {}, {}],
        "lanes": [
            {"service": 0, "incoming": 1, "outgoing": [2, 3]},
            {"service": 1, "incoming": 0, "outgoing": [1]},
        ],
        "neighbors": [msg, dict(msg, kind="downstream"), dict(msg, road=0, age_s=None)],
    }
    ids, features = edges(obs)
    assert ids.tolist() == [0, 1]
    assert features[:, 0].tolist() == [1, 0]


def test_attention_padding_and_update():
    torch.manual_seed(42)
    base = Policy()
    graph = GraphPolicy(base, True)
    local = [
        (torch.randn(n, 18), torch.randn(7), torch.tensor([True, False] + [True] * n))
        for n in (2, 4)
    ]
    ids = torch.tensor([0, 1, 0])
    data = torch.randn(3, 10)
    states = [(*local[0], (ids, data)), (*local[1], (ids[:0], data[:0]))]
    torch.testing.assert_close(base(local)[0].probs, graph(states)[0].probs)
    samples = [(s, 0, 0.0, float(i), 1.0) for i, s in enumerate(states)]
    opt = torch.optim.Adam(graph.parameters())
    initial = graph.score[0].weight.detach().clone()
    for _ in range(2):
        update(graph, opt, samples)
    assert not torch.equal(graph.score[0].weight, initial)
    alone = graph([states[0]])[0].probs
    reverse = graph([(*local[0], (ids.flip(0), data.flip(0)))])[0].probs
    torch.testing.assert_close(alone, reverse)
    torch.testing.assert_close(alone[0], graph(states)[0].probs[0, :4])
    assert not graph(states)[0].probs[:, 1].any()
