import numpy as np


def paired_costs(base, candidate):
    """Resample whole seed pairs, keeping the evaluation suite fixed."""
    a, b = np.asarray(base, dtype=float), np.asarray(candidate, dtype=float)
    if (
        a.ndim != 1
        or a.size < 2
        or a.shape != b.shape
        or not (np.isfinite(a).all() and np.isfinite(b).all() and (a > 0).all())
    ):
        raise ValueError("Expected paired costs with positive baseline")
    ids = np.random.default_rng(42).integers(len(a), size=(20000, len(a)))
    estimates = 100 * (b[ids].sum(axis=1) / a[ids].sum(axis=1) - 1)
    return {
        "cost_change_pct": 100 * (b.sum() / a.sum() - 1),
        "seed_bootstrap_95_pct": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "wins": int((b < a).sum()),
        "ties": int((b == a).sum()),
        "per_seed_pct": (100 * (b / a - 1)).tolist(),
    }
