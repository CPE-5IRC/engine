def measurements(row):
    p = row["reward"]["pedestrians"]
    return [
        row["config"],
        row["reward"]["vehicles"]["requested"],
        p["requested"],
        p["wait_s"],
    ]


def update(value, rate, episodes, refs):
    total = observed = baseline = 0
    for row, ref in zip(episodes, refs, strict=True):
        data = measurements(row)
        if data[:3] != ref[:3]:
            raise ValueError("Unpaired pedestrian demand")
        total += data[2]
        observed += data[3]
        baseline += ref[3]
    gap = (observed - 1.01 * baseline) / total if total else 0.0
    new = max(0.0, min(10.0, value + rate * gap))
    return {
        "multiplier": value,
        "next_multiplier": new,
        "wait_gap_s": gap,
        "reference_wait_s": baseline,
        "pedestrian_count": total,
    }
