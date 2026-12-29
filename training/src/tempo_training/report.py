"""Sums up a comparison of controllers, as text or as a single HTML file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tempo_sim.viewer import fill

# Values per city, for each run of each controller, for each demand multiplier.
# A trained controller has one run per training seed. The first controller is the reference.
Runs = dict[str, list[dict[str, np.ndarray]]]
Results = dict[float, Runs]


def gap(runs: Runs, name: str) -> tuple[float, float, list[float]]:
    """Change of delay against the reference in %, its 95 % interval over traffic, and the value of every run."""
    base = next(iter(runs.values()))[0]["delay"]
    each = np.array([(r["delay"] - base) / base.mean() * 100 for r in runs[name]])
    cities = each.mean(0)
    return float(cities.mean()), float(1.96 * cities.std(ddof=1) / len(cities) ** 0.5), each.mean(1).tolist()


def mean(runs: list[dict[str, np.ndarray]]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def table(runs: Runs) -> str:
    reference = next(iter(runs))
    keys = list(runs[reference][0])
    lines = [f"{'controller':<14}" + "".join(f"{k:>12}" for k in keys) + f"{'vs ' + reference:>20}  every run"]
    for name, versions in runs.items():
        change, spread, each = gap(runs, name)
        values = mean(versions)
        lines.append(
            f"{name:<14}"
            + "".join(f"{values[k]:>12.2f}" for k in keys)
            + f"{change:>12.1f} ± {spread:3.1f} %  "
            + " ".join(f"{x:.1f}" for x in each)
        )
    return "\n".join(lines)


def write(file: Path, results: Results, scenario: str, episode: float) -> None:
    first = next(iter(results.values()))
    data = {
        "scenario": scenario,
        "minutes": round(episode / 60),
        "cities": len(next(iter(first.values()))[0]["delay"]),
        "seeds": max(len(versions) for versions in first.values()),
        "loads": [
            {
                "scale": scale,
                "rows": [
                    dict(zip(("change", "spread", "each"), gap(runs, name), strict=True)) | {"name": name} | mean(v)
                    for name, v in runs.items()
                ],
            }
            for scale, runs in results.items()
        ],
    }
    file.write_text(fill(Path(__file__).with_name("report.html").read_text(), data))
