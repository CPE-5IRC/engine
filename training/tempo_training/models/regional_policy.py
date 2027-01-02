import torch
from torch import nn
from torch.distributions import Categorical, Independent
from torch.nn.utils.rnn import pad_sequence

from tempo_training.models.policy import Policy, encode
from tempo_training.models.zone_partition import partition

WIDTH = 4


class RegionLayout:
    def __init__(self, meta, seed):
        self.zones = partition(meta["adjacent"], seed, limit=WIDTH)
        self.roads = meta["roads"]
        self.links = {}

    def encode(self, rows, locked):
        keys = []
        states = []
        for i, nodes in enumerate(self.zones):
            if not any(k in rows for k in nodes):
                continue
            keys.append(i)
            observations = [rows[k] if k in rows else locked[k] for k in nodes]
            if i not in self.links:
                index = {k: j for j, k in enumerate(nodes)}
                links = set()
                for j, (k, obs) in enumerate(zip(nodes, observations, strict=True)):
                    roads = self.roads[k]
                    for lane in obs["lanes"]:
                        up = roads["up"][lane["incoming"]]
                        if up in index and up != k:
                            links.add((j, lane["service"], index[up], 0))
                        for road in lane["outgoing"]:
                            down = roads["down"][road]
                            if down in index and down != k:
                                links.add((j, lane["service"], index[down], 1))
                self.links[i] = sorted(links)
            nodes_encoded = []
            for key, obs in zip(nodes, observations, strict=True):
                x, c, mask = encode(obs)
                if key not in rows:
                    # Locked nodes provide observations only. Dummy action has probability one.
                    mask.zero_()
                    mask[0] = True
                nodes_encoded.append((x, c, mask))
            states.append((nodes_encoded, self.links[i]))
        return keys, states

    def labels(self, keys, teacher):
        return [
            [teacher.get(k, 0) for k in self.zones[i]]
            + [0] * (WIDTH - len(self.zones[i]))
            for i in keys
        ]

    def unpack(self, keys, actions, rows):
        result = {
            k: a[j]
            for i, a in zip(keys, actions, strict=True)
            for j, k in enumerate(self.zones[i])
            if k in rows
        }
        if result.keys() != rows.keys():
            raise ValueError("Incomplete regional action")
        return result

    def returns(self, streams):
        return {
            i: [
                sum(step) / len(nodes)
                for step in zip(*(streams[k] for k in nodes), strict=True)
            ]
            for i, nodes in enumerate(self.zones)
        }


class RegionalPolicy(Policy):
    regional = True

    def __init__(self, base, attention):
        super().__init__()
        self.load_state_dict(base.state_dict())
        self.zone_context = nn.Linear(39, 32, bias=False)
        self.message = nn.Linear(41, 32, bias=False)
        for layer in (self.zone_context, self.message):
            nn.init.zeros_(layer.weight)
        self.score = (
            nn.Sequential(nn.Linear(73, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1))
            if attention
            else None
        )

    def forward(self, states):
        flat = []
        owners = []
        slots = []
        links = []
        for b, (nodes, edges) in enumerate(states):
            start = len(flat)
            links.extend(
                (start + i, service, start + j, kind) for i, service, j, kind in edges
            )
            flat.extend(nodes)
            owners.extend([b] * len(nodes))
            slots.extend(range(WIDTH * b, WIDTH * b + len(nodes)))
        rows, contexts, masks = zip(*flat, strict=True)
        emb = self.service(pad_sequence(rows, batch_first=True))
        n, w, _ = emb.shape
        sizes = torch.tensor([len(row) for row in rows])
        real = torch.arange(w)[None, :] < sizes[:, None]
        node = torch.cat(
            [(emb * real.unsqueeze(-1)).sum(1) / sizes[:, None], torch.stack(contexts)],
            dim=1,
        )
        owner = torch.tensor(owners)
        count = torch.bincount(owner)
        zone = (
            node.new_zeros(len(states), 39).index_add(0, owner, node) / count[:, None]
        )
        emb = emb + self.zone_context(zone)[owner, None, :]
        if links:
            dst, service, src, kind = torch.tensor(links).T
            indices = dst * w + service
            edge = torch.cat([node[src], nn.functional.one_hot(kind, 2).float()], dim=1)
            embedding = emb.flatten(0, 1)
            weights = edge.new_ones(len(links), 1)
            if self.score is not None:
                weights = (
                    self.score(torch.cat([embedding[indices], edge], dim=1))
                    .clamp(-20, 20)
                    .exp()
                )
            # A zero message permits ignoring a single neighbor.
            denom = edge.new_ones(n * w, 1).index_add(0, indices, weights)
            messages = self.message(edge) * weights / denom[indices]
            emb = embedding.index_add(0, indices, messages).view_as(emb)
        dist, v = self.heads(emb, rows, contexts, masks)
        logits = emb.new_full((len(states) * WIDTH, w + 2), -torch.inf)
        logits[:, 0] = 0
        logits = logits.index_copy(0, torch.tensor(slots), dist.logits)
        joint = Independent(
            Categorical(logits=logits.view(len(states), WIDTH, w + 2)), 1
        )
        values = v.new_zeros(len(states)).index_add(0, owner, v) / count
        return joint, values
