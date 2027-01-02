def feasible(m, ref):
    return (
        m["cost"] < ref["cost"]
        and m["vehicles"] < ref["vehicles"]
        and m["pedestrians"] <= 1.01 * ref["pedestrians"]
    )


def ranking(m, ref):
    if feasible(m, ref):
        return (0, m["cost"], m["pedestrians"])
    return (
        1,
        sum(
            max(0, m[k] / ref[k] - limit)
            for k, limit in (("cost", 1), ("vehicles", 1), ("pedestrians", 1.01))
        ),
        m["cost"],
    )
