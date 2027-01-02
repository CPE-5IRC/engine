KINDS = ("corridor", "grid", "irregular", "river")


def feasible(m, ref):
    return (
        m["cost"] < ref["cost"]
        and m["vehicles"] < ref["vehicles"]
        and m["pedestrians"] <= ref["pedestrians"] + 1.0
    )


def rank(m, ref):
    if feasible(m, ref):
        return (0, m["cost"], m["pedestrians"])
    limits = {**ref, "pedestrians": ref["pedestrians"] + 1.0}
    return (1, sum(max(0, m[k] / v - 1) for k, v in limits.items()), m["cost"])


def suite():
    cases = []
    for k, kind in enumerate(KINDS):
        for rep in range(3):
            city = {
                "topology": kind,
                "intersections": 6,
                "main_roads": 1,
                "signalized_ratio": 1,
                "max_lanes": 2,
                "turning_lanes": False,
                "pedestrian_crossings": True,
                "seed": 151000000 + 10 * k + rep,
            }
            for level, (profile, rate) in enumerate([("steady", 900), ("peak", 1650)]):
                for ped in (150, 750):
                    cases.append(
                        {
                            "city": city,
                            "traffic": {
                                "seed": 151002000 + 2 * rep + level,
                                "profile": profile,
                                "vehicles_per_hour": rate,
                                "duration_s": 300,
                                "pedestrians_per_hour": ped,
                            },
                        }
                    )
    return cases


def signature(rows):
    return [
        (
            r["config"],
            r["reward"]["vehicles"]["requested"],
            r["reward"]["pedestrians"]["requested"],
        )
        for r in rows
    ]
