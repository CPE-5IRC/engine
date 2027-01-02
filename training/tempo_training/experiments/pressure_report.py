from tempo_training.evaluation.summary import summarize

GROUPS = ("vehicles", "pedestrians")


def metrics(rows):
    result = summarize(rows)
    counts = [sum(r["reward"][g]["requested"] for r in rows) for g in GROUPS]
    if min(counts) <= 0:
        raise ValueError("Both groups must be represented")
    result["sum_s"] = sum(result[g] for g in GROUPS)
    result["pooled_s"] = sum(
        r["reward"][g]["wait_s"] for r in rows for g in GROUPS
    ) / sum(counts)
    for g in GROUPS:
        result[f"{g}_max_s"] = max(r["reward"][g]["max_wait_s"] for r in rows)
    return result
