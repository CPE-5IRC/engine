import math
from statistics import mean

from tempo_training.evaluation.robustness import rank
from tempo_training.experiments.pedestrian_campaign import ARMS, SEEDS


def choose(validation):
    # Rank by the number meeting all constraints, then cost on common seeds.
    candidates = []
    for step, r in validation.items():
        if len(r["common"]) < len(SEEDS) // 2:
            continue
        for arm, m in r["stats"].items():
            candidates.append((-m["feasible"], m["cost"], m["over60"], step, arm))
    if not candidates:
        raise ValueError("Too few reliable validation runs for architecture study")
    *_, best, arm = min(candidates)
    optimal = {}
    fallback = []
    for seed in validation[best]["common"]:
        options = [
            (rank(r["scores"][arm][seed], r["reference"]), step)
            for step, r in validation.items()
            if seed in r["scores"][arm]
        ]
        score, step = min(options)
        optimal[seed] = step * 4
        if score[0]:
            fallback.append(seed)
    avg = mean(optimal.values())
    last = max(validation)
    degraded = best < last
    budget = math.ceil(avg * 1.2 / 4) if degraded else last
    return {
        "arm": arm,
        "weight": ARMS[arm],
        "best_shared_episodes": best * 4,
        "optimal_episodes": optimal,
        "fallback_seeds": fallback,
        "mean_episodes": avg,
        "earlier_peak": degraded,
        "budget_episodes": budget * 4,
    }
