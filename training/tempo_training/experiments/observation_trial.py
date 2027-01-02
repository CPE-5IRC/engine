import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from tempo_training.models.graph_policy import GraphPolicy
from tempo_training.models.policy import Policy, encode


class Extra(Policy):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.memory = nn.GRU(19, 16, batch_first=True)
        if kind == "lanes":
            self.lane = nn.Sequential(nn.Linear(7, 16), nn.Tanh())
        self.project = nn.Linear(38 if kind == "history" else 16, 32, bias=False)
        nn.init.zeros_(self.project.weight)

    def temporal(self, obs, t, past):
        rows, ctx, mask = encode(obs)
        if self.kind == "lanes":
            groups = [[] for _ in rows]
            for l in obs["lanes"]:
                groups[l["service"]].append(
                    [
                        l["upstream_present"],
                        l["stop_present"],
                        l["estimated_vehicles"] / 5,
                        (l["entries_10s"] or 0) / 5,
                        (l["exits_10s"] or 0) / 5,
                        l["presence_10s"] or 0,
                        len(l["outgoing"]) == 1,
                    ]
                )
            extra = [
                torch.tensor(g, dtype=torch.float32).reshape(-1, 7) for g in groups
            ]
        else:
            past.append((t, rows))
            while past[0][0] < t - 30:
                past.pop(0)

            def timed(u, x):
                return torch.cat((x, x.new_full((len(x), 1), (t - u) / 30)), 1)

            if self.kind == "history":
                # Last decision at or before each lag. Zero means unavailable.
                extra = torch.cat(
                    [
                        next(
                            (timed(u, x) for u, x in reversed(past) if u <= t - lag),
                            rows.new_zeros(len(rows), 19),
                        )
                        for lag in (10, 20)
                    ],
                    1,
                )
            else:
                extra = torch.stack([timed(u, x) for u, x in past])
        return rows, ctx, mask, extra

    def forward(self, states):
        rows, ctx, masks, extra = zip(*states, strict=True)
        base = self.service(pad_sequence(rows, batch_first=True))
        sizes = [len(r) for r in rows]
        if self.kind == "history":
            x = pad_sequence(extra, batch_first=True)
        elif self.kind == "lanes":
            lanes = [g for groups in extra for g in groups]
            lengths = torch.tensor([len(g) for g in lanes])
            padded = pad_sequence(lanes, batch_first=True)
            valid = torch.arange(padded.size(1))[None, :] < lengths[:, None]
            pooled = (self.lane(padded) * valid.unsqueeze(-1)).sum(
                1
            ) / lengths.clamp_min(1)[:, None]
            x = pad_sequence(pooled.split(sizes), batch_first=True)
        else:
            sequences = [s for chunk in extra for s in chunk.unbind(1)]
            lengths = torch.tensor([len(s) for s in sequences])
            out, _ = self.memory(pad_sequence(sequences, batch_first=True))
            last = out[torch.arange(len(sequences)), lengths - 1]
            x = pad_sequence(last.split(sizes), batch_first=True)
        return self.heads(base + self.project(x), rows, ctx, masks)


def build(arm):
    if arm in ("history", "lanes", "gru"):
        return Extra(arm)
    if arm in ("gat", "mean"):
        return GraphPolicy(Policy(), arm == "gat")
    if arm == "sac":
        from tempo_training.experiments.discrete_trial import SAC

        return SAC()
    return Policy()
