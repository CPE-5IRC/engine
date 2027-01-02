import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from tempo_training.models.policy import Policy, encode


def edges(obs):
    incoming = [set() for _ in obs["services"]]
    outgoing = [set() for _ in obs["services"]]
    for lane in obs["lanes"]:
        incoming[lane["service"]].add(lane["incoming"])
        outgoing[lane["service"]].update(lane["outgoing"])
    indices, features = [], []
    for msg in obs["neighbors"]:
        if msg["age_s"] is None:
            continue
        upstream = msg["kind"] == "release"
        row = [
            upstream,
            not upstream,
            msg["age_s"] / 2,
            msg["movement"] == "green",
            msg["movement"] == "yellow",
            (msg["dedicated_exits_10s"] or 0) / 10,
            (msg["shared_exits_10s"] or 0) / 10,
            (msg["departures_10s"] or 0) / 10,
            msg["presence_10s"] or 0,
            msg["dedicated_exits_10s" if upstream else "departures_10s"] is not None,
        ]
        for service, roads in enumerate(incoming if upstream else outgoing):
            if msg["road"] in roads:
                indices.append(service)
                features.append(row)
    return torch.tensor(indices, dtype=torch.long), torch.tensor(
        features, dtype=torch.float32
    ).reshape(-1, 10)


class GraphPolicy(Policy):
    neighbors = True

    def __init__(self, base, attention):
        super().__init__()
        self.load_state_dict(base.state_dict())
        self.message = nn.Linear(10, 32, bias=False)
        nn.init.zeros_(self.message.weight)
        self.score = (
            nn.Sequential(
                nn.Linear(42, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1, bias=False)
            )
            if attention
            else None
        )

    @staticmethod
    def encode(obs):
        return (*encode(obs), edges(obs))

    def forward(self, states):
        rows, contexts, masks, links = zip(*states, strict=True)
        local = self.service(pad_sequence(rows, batch_first=True))
        flat = local.flatten(0, 1)
        if any(len(i) for i, _ in links):
            ids = torch.cat([i + b * local.size(1) for b, (i, _) in enumerate(links)])
            features = torch.cat([f for _, f in links])
            # Include a zero message per service, even for an isolated junction.
            if self.score is None:
                weights = features.new_ones(len(ids), 1)
            else:
                scores = self.score(torch.cat((flat[ids], features), dim=1))
                weights = scores.clamp(-20, 20).exp()
            denom = flat.new_ones(len(flat), 1).index_add(0, ids, weights)
            messages = self.message(features) * weights / denom[ids]
            local = flat.index_add(0, ids, messages).view_as(local)
        return self.heads(local, rows, contexts, masks)
