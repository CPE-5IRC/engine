import random

from tempo_training.evaluation.robustness import signature


def delta(a, b):
    return 100 * (a / b - 1)


def paired(rows, ref):
    assert signature(rows) == signature(ref)
    if any(not r["valid"] for r in rows + ref):
        return {}
    totals = {}
    for r, b in zip(rows, ref, strict=True):
        k = r["config"]["city"]["seed"]
        a = totals.setdefault(k, [0, 0])
        a[0] += r["reward"]["vehicles"]["wait_s"]
        a[1] += b["reward"]["vehicles"]["wait_s"]
    rng = random.Random(6127)
    values = list(totals.values())
    samples = []
    for _ in range(5000):
        x, y = zip(*rng.choices(values, k=len(values)))
        samples.append(delta(sum(x), sum(y)))
    samples.sort()
    return {
        "cities": len(values),
        "wins": sum(x < y for x, y in values),
        "low": samples[124],
        "high": samples[4874],
    }
