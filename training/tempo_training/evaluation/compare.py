"""Compare a policy and actuated control on identical city and demand seeds."""

import json

import torch

from tempo_training.evaluation.metrics import metrics
from tempo_training.learning.campaign import build, guide
from tempo_training.learning.curriculum import child, metro, save
from tempo_training.learning.ppo import episode
from tempo_training.paths import OUT, output_key
from tempo_training.replay.day import short_case


def scenarios(split):
    if split == "demo":
        return [(short_case(), 50)]
    if split == "validation":
        return [
            (
                metro(
                    731000000 + i, 5, 4, i % 3, [1, 1.5, 2.2, 2.2, 1, 1.5][i], 360, 0.55
                ),
                p,
            )
            for i, p in enumerate([0, 25, 50, 75, 100, 50])
        ]
    base = {"test": 732000000, "fresh": 733000000}[split]
    return [
        (
            metro(base + i, 5 + (i // 3) % 3, 4 + (i // 3) % 3, i % 3, x, 600, 0.55),
            25 * ((i // 3 + i % 3) % 5),
        )
        for x in (1, 1.5, 2.2)
        for i in range(15)
    ]


def evaluate(weights, split):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = build(state["arm"], state.get("seed", 208101))
    model.load_state_dict(state["model"])
    model.audit_crossings = model.emissions = True
    cases = scenarios(split)
    folder = OUT / "evaluation" / output_key(weights) / split
    folder.mkdir(parents=True, exist_ok=True)
    scores = {}
    for mode in ("actuated", "evaluation"):
        rows = []
        with child("loops") as proc:
            for i, (case, gps) in enumerate(cases):
                guide(model, gps)
                _, row = episode(proc, model, case, mode)
                row["gps"] = gps
                if row["config"] != case:
                    raise ValueError("Unexpected scenario")
                save(folder / f"{mode}-{i}.json", row)
                rows.append(row)
        scores[mode] = metrics(rows)
    save(folder / "summary.json", scores)
    print(json.dumps(scores, indent=2))
    if any("invalid" in row for row in scores.values()):
        raise SystemExit("Incomplete simulations. See " + str(folder))
