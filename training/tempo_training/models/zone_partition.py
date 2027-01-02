import random
from collections import Counter


def partition(graph, seed, limit=4):
    """Random adjacent merges, prioritizing isolated signals. Keep disconnected islands separate."""
    if limit < 1:
        raise ValueError("Invalid zone capacity")
    rng = random.Random(seed)
    zones = [{k} for k in sorted(graph)]
    edges = sorted(
        {tuple(sorted((k, n))) for k, ns in graph.items() for n in ns if k != n}
    )
    while True:
        owner = {k: i for i, z in enumerate(zones) for k in z}
        pairs = sorted(
            {
                tuple(sorted((owner[a], owner[b])))
                for a, b in edges
                if owner[a] != owner[b]
            }
        )
        choices = [
            (min(len(zones[i]), len(zones[j])), rng.random(), i, j)
            for i, j in pairs
            if len(zones[i]) + len(zones[j]) <= limit
        ]
        if not choices:
            return [sorted(z) for z in zones]
        _, _, i, j = min(choices)
        zones[i].update(zones.pop(j))


def assess(graph, zones):
    owner = {k: i for i, z in enumerate(zones) for k in z}
    links = {tuple(sorted((k, n))) for k, ns in graph.items() for n in ns if k != n}
    broken = 0
    for z in zones:
        if len(z) == 1:
            continue
        seen = {z[0]}
        while True:
            new = seen | {b for a in seen for b in graph[a] if b in z}
            if new == seen:
                break
            seen = new
        broken += len(seen) < len(z)
    return Counter(
        links=len(links),
        internal=sum(owner[a] == owner[b] for a, b in links),
        multi=sum(len(z) > 1 for z in zones),
        disconnected=broken,
        single=sum(len(z) == 1 for z in zones),
    )
