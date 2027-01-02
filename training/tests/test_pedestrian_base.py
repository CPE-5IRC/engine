from tempo_training.experiments.pedestrian_base_report import extremes


def test_alignment_by_identifier():
    def case(w):
        return {
            "config": {"city": {"seed": 123}},
            "reward": {
                "vehicles": {"requested": 0},
                "pedestrians": {"requested": len(w)},
            },
            "walk_audit": w,
            "walk_waits": sorted(t for t, _, _ in w.values()),
        }

    ref = case({"a": [188, 163, "x"], "b": [79, 51, "y"], "c": [80, 0, None]})
    model = case({"b": [185, 116, "y"], "a": [61, 0, "x"], "c": [80, 0, None]})
    records = extremes([model], [ref])
    assert [(r["wait"], r["reactive"]) for r in records] == [(185, 79), (61, 188)]
    assert sum(min(r["wait"], r["reactive"]) > 80 for r in records) == 0
