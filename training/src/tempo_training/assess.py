"""Command line: compares controllers on changed days that no training has seen.

Every controller meets the same days: same vehicles, same drift, same closed street. The gap between two
controllers is therefore measured day by day, which is far more precise than comparing two averages.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tempo_engine.control import Controller, GuidedPlanner, Planner, PolicyController
from tempo_engine.control.learned import Relay
from tempo_engine.control.planner import PlanMap, PlannerConfig

from .evaluate import TEST_SEED, run, twin_controllers
from .guided import base
from .scenario import Scenario, load
from .situations import Calendar, Day, closable
from .streets import known_streets

VALIDATION_SEED = 800_000_000  # to choose between variants, so that the final test is only used once
BATCH = 64  # cities simulated together


def kept_days(scenario: Scenario, count: int, seed: int) -> list[Day]:
    """Days of the test, whose closed streets were never closed in training."""
    sim = scenario.environment(1, "cpu").sim
    roads = closable(sim.compiled, sim.demand, scenario.situations.closed_flow)
    calendar = Calendar(scenario.situations, scenario.demand_range, roads, seed=seed, kept=True)
    return calendar.draw(list(range(seed, seed + count)))


def trained(file: str, streets: PlanMap) -> Controller:
    """A policy of tempo-guide, or of tempo-train."""
    device = streets.plan.device
    if "level" in torch.load(file, map_location="cpu", weights_only=True):
        return PolicyController.load(file, device, streets)
    return GuidedPlanner.load(file, streets)


def relayed(file: str, streets: PlanMap) -> Relay:
    """A policy of tempo-train, replaced by the planner in dense traffic."""
    return Relay(PolicyController.load(file, streets.plan.device, streets).policy, streets)


def play(scenario: Scenario, controller: Controller | None, days: list[Day], device: str | None) -> dict:
    parts = [run(scenario, controller, days=days[i : i + BATCH], device=device) for i in range(0, len(days), BATCH)]
    return {key: np.concatenate([p[key] for p in parts]).tolist() for key in parts[0]}


def gap(values: np.ndarray, reference: np.ndarray, draws: int = 4000) -> tuple[float, float, float]:
    """Relative change of the mean in %, with its 95 % interval over the days (paired bootstrap)."""
    rows = np.random.default_rng(0).integers(0, len(values), (draws, len(values)))
    spread = values[rows].mean(1) / reference[rows].mean(1)
    low, high = np.percentile(spread, [2.5, 97.5])
    return tuple(float((x - 1) * 100) for x in (values.mean() / reference.mean(), low, high))


def groups(days: list[Day], scales: tuple[float, float]) -> dict[str, np.ndarray]:
    """Kinds of days, as masks."""
    level = np.array([d.scale for d in days])
    start = np.array([d.start for d in days])
    closed = np.array([d.closed is not None for d in days])
    cuts = np.linspace(*scales, 4)
    out = {"all days": np.ones(len(days), bool)}
    for name, low, high in zip(("light", "medium", "heavy"), cuts[:-1], cuts[1:], strict=True):
        out[f"{name} traffic"] = (level >= low) & (level < high)
    out |= {f"from {s / 3600:g} h": start == s for s in np.unique(start)}
    out |= {"closed street": closed, "open streets": ~closed}
    return {k: v for k, v in out.items() if v.sum() > 1}


def summary(results: dict[str, dict], kinds: dict[str, np.ndarray], reference: str, key: str) -> str:
    """Change of every controller against the reference, for each kind of day."""
    ref = np.array(results[reference][key])
    names = [n for n in results if n != reference]
    lines = [f"{key} against {reference}", f"{'':<16}{'days':>5}{reference:>10}" + "".join(f"{n:>24}" for n in names)]
    for kind, rows in kinds.items():
        cells = ""
        for name in names:
            mean, low, high = gap(np.array(results[name][key])[rows], ref[rows])
            cells += f"{f'{mean:+.1f} % [{low:+.1f} {high:+.1f}]':>24}"
        lines.append(f"{kind:<16}{rows.sum():>5}{ref[rows].mean():>10.1f}{cells}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output", type=Path, help="JSON file with every day of every controller")
    parser.add_argument("--plan", type=Path, required=True, help="plan found by tempo-optimise, used in training")
    parser.add_argument(
        "--model", action="append", default=[], metavar="NAME=FILE", help="policy of tempo-guide or tempo-train"
    )
    parser.add_argument(
        "--relay", action="append", default=[], metavar="NAME=FILE", help="same, with the planner in dense traffic"
    )
    parser.add_argument("--planner", action="append", default=[], metavar="NAME=FILE", help="other constants, in JSON")
    parser.add_argument("--only", nargs="*", help="references to play, all by default")
    parser.add_argument("--days", type=int, default=128)
    parser.add_argument("--final", action="store_true", help="the final test, instead of the validation days")
    parser.add_argument("--device")
    args = parser.parse_args()
    scenario, _ = load(args.config)
    days = kept_days(scenario, args.days, TEST_SEED if args.final else VALIDATION_SEED)
    streets = base(scenario, args.plan, args.device)
    makers: dict[str, Callable[[], Controller | None]] = {
        "fixed": lambda: None,
        "planner": lambda: Planner(known_streets(scenario, device=args.device)),
    }
    makers |= {name: lambda c=c: c for name, c in twin_controllers(scenario, args.plan, args.device).items()}
    if args.only is not None:
        makers = {name: make for name, make in makers.items() if name in args.only}
    for item in args.planner:
        name, _, file = item.partition("=")
        raw = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(Path(file).read_text()).items()}
        makers[name] = lambda raw=raw: Planner(streets, PlannerConfig(**raw))
    for item in args.model:
        name, _, file = item.partition("=")
        makers[name] = lambda file=file: trained(file, streets)
    for item in args.relay:
        name, _, file = item.partition("=")
        makers[name] = lambda file=file: relayed(file, streets)
    results = {}
    for name, make in makers.items():
        results[name] = play(scenario, make(), days, args.device)
        print(name, round(float(np.mean(results[name]["delay"])), 1), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"days": [asdict(d) for d in days], "results": results}))
    kinds = groups(days, scenario.demand_range)
    for reference in {"fixed", "twin + planner"} & set(results):
        for key in ("cost", "delay"):
            print("\n" + summary(results, kinds, reference, key))
        for key in ("walk_wait", "stops", "petrol"):
            print("\n" + summary(results, {"all days": kinds["all days"]}, reference, key))


if __name__ == "__main__":
    main()
