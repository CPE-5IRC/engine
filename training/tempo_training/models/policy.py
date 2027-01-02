import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence


def encode(obs):
    """Fixed units, no IDs or global state. One vector per legal or locked service."""
    groups = [[] for _ in obs["services"]]
    for lane in obs["lanes"]:
        groups[lane["service"]].append(lane)
    rows = []
    for i, (s, lanes) in enumerate(zip(obs["services"], groups, strict=True)):
        n = max(1, len(lanes))
        rows.append(
            [
                i == obs["service"],
                s["pending"],
                s["waiting_s"] / 60,
                s["red_remaining_s"] / 10,
                s["since_green_s"] is not None,
                min(s["since_green_s"] or 0, 180) / 60,
                bool(s["crossings"]),
                sum(s["crossings"]) / 4,
                len(lanes) / 4,
                sum(l["upstream_present"] for l in lanes) / n,
                sum(l["stop_present"] for l in lanes) / n,
                sum(l["estimated_vehicles"] for l in lanes) / 10,
                sum(l["entries_10s"] or 0 for l in lanes) / 10,
                sum(l["exits_10s"] or 0 for l in lanes) / 10,
                sum(l["presence_10s"] or 0 for l in lanes) / n,
                sum(obs["lengths_m"][l["incoming"]] for l in lanes) / n / 150,
                sum(len(l["outgoing"]) == 1 for l in lanes) / n,
                obs["action_mask"][i + 2],
            ]
        )
    context = [obs["mode"] == m for m in ("rest", "green", "yellow", "clearance")]
    context.extend(
        [min(obs["elapsed_s"], 120) / 30, obs["window_s"] / 10, len(rows) / 4]
    )
    return (
        torch.tensor(rows, dtype=torch.float32),
        torch.tensor(context),
        torch.tensor(obs["action_mask"]),
    )


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.service = nn.Sequential(
            nn.Linear(18, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh()
        )
        self.context = nn.Sequential(nn.Linear(39, 48), nn.Tanh())
        self.open = nn.Sequential(nn.Linear(80, 32), nn.Tanh(), nn.Linear(32, 1))
        self.special = nn.Linear(48, 2)
        self.value = nn.Sequential(nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, states):
        rows, contexts, masks = zip(*states, strict=True)
        embedded = self.service(pad_sequence(rows, batch_first=True))
        return self.heads(embedded, rows, contexts, masks)

    def heads(self, embedded, rows, contexts, masks):
        allowed = pad_sequence(masks, batch_first=True, padding_value=False)
        if not allowed.any(dim=1).all():
            raise ValueError("Empty action mask")
        lengths = torch.tensor([len(row) for row in rows])
        real = torch.arange(embedded.size(1))[None, :] < lengths[:, None]
        pooled = (embedded * real.unsqueeze(-1)).sum(1) / lengths[:, None]
        h = self.context(torch.cat([pooled, torch.stack(contexts)], dim=1))
        service_logits = self.open(
            torch.cat([embedded, h[:, None, :].expand(-1, embedded.size(1), -1)], dim=2)
        ).squeeze(-1)
        logits = torch.cat([self.special(h), service_logits], dim=1)
        if getattr(self, "action_values", False):
            return logits
        return Categorical(logits=logits.masked_fill(~allowed, -torch.inf)), self.value(
            h
        ).squeeze(1)


class MAPPOPolicy(Policy):
    central = True

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.network_value = nn.Sequential(
                nn.Linear(17, 32), nn.Tanh(), nn.Linear(32, 1)
            )
        nn.init.zeros_(self.network_value[-1].weight)
        nn.init.zeros_(self.network_value[-1].bias)

    def forward(self, states):
        if len(states[0]) == 3:
            return super().forward(states)
        dist, local = super().forward([s[:3] for s in states])
        network = torch.stack([s[3] for s in states])
        return dist, local + self.network_value(network).squeeze(1)
