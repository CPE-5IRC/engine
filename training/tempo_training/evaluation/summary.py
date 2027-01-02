def summarize(rows):
    if not rows or not all(r["valid"] for r in rows):
        raise ValueError("Missing or incomplete evaluations")
    totals = {"cost": -sum(r["reward"]["return"] for r in rows)}
    for group in ("vehicles", "pedestrians"):
        items = [r["reward"][group] for r in rows]
        n = sum(c["requested"] for c in items)
        totals[group] = sum(c["wait_s"] for c in items) / n if n else None
    return totals
