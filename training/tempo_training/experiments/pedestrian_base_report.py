from tempo_training.evaluation.robustness import signature


def extremes(rows, ref):
    assert signature(rows) == signature(ref)
    records = []
    for i, (r, b) in enumerate(zip(rows, ref, strict=True)):
        audit = r["walk_audit"]
        assert audit.keys() == b["walk_audit"].keys()
        assert sorted(v[0] for v in audit.values()) == r["walk_waits"]
        for p, (t, locked, k) in audit.items():
            baseline, ref_locked, owner = b["walk_audit"][p]
            assert owner == k and 0 <= locked <= t
            if max(t, baseline) > 80:
                records.append(
                    {
                        "case": i,
                        "city": r["config"]["city"]["seed"],
                        "pedestrian": p,
                        "junction": k,
                        "wait": t,
                        "locked": locked,
                        "reactive": baseline,
                        "reactive_locked": ref_locked,
                    }
                )
    return records
