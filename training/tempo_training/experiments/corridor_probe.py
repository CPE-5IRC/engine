from copy import deepcopy

from tempo_training.evaluation.robustness import suite


def cases():
    rows = []
    for i in range(6):
        for r in deepcopy(suite()[:4]):
            r["city"]["seed"] = 152000000 + i
            r["traffic"]["seed"] = (
                152002000 + 2 * i + int(r["traffic"]["profile"] == "peak")
            )
            rows.append(r)
    return rows
