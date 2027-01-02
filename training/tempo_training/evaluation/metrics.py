from math import ceil

from tempo_training.evaluation.summary import summarize


def metrics(rows):
    if not all(r["valid"] for r in rows):
        return {"invalid": sum(not r["valid"] for r in rows)}
    waits = sorted(t for r in rows for t in r["walk_waits"])
    grams = sum(r["emissions"]["co2_g"] for r in rows)
    cars = sum(r["emissions"]["vehicles"] for r in rows)
    km = sum(r["emissions"]["km"] for r in rows)
    return dict(
        **summarize(rows),
        p99=waits[ceil(0.99 * len(waits)) - 1],
        maximum=max(waits),
        over60=sum(t > 60 for t in waits),
        people=len(waits),
        cars=cars,
        kg=grams / 1000,
        g_car=grams / cars,
        g_km=grams / km,
    )


def rank(m):
    return (max(m["p99"] - 60, 0) + max(m["maximum"] - 80, 0), m["vehicles"])
