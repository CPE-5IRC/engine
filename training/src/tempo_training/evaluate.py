"""Compares controllers on the same traffic, with the same sensors and the same safety rules."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tempo_engine.control import LEVELS, Actuated, AssistedTimetable, Controller, MaxPressure, Planner, PolicyController
from tempo_engine.control.timetable import load as load_plan

from .optimise import REFLEXES
from .report import Results, table, write
from .scenario import Scenario, load
from .situations import Day
from .streets import known_streets

TEST_SEED = 900_000_000  # training never reaches these seeds


def run(
    scenario: Scenario,
    controller: Controller | None,
    *,
    cities: int = 20,
    seed: int = TEST_SEED,
    scale: float = 1.0,
    days: list[Day] | None = None,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """One value per city, with the fixed plan of the city when there is no controller.

    ``days`` replaces ``cities``, ``seed`` and ``scale`` when the days are not ordinary ones.

    Delays count every vehicle that asked to enter, arrived or not. ``fast`` is the share of vehicles
    more than 5 km/h over the limit when they pass a light, in %.
    ``petrol`` is in l/100 km and ``electricity`` in kWh/100 km, vehicles kept outside included.
    """
    env = scenario.environment(len(days) if days else cities, device)
    reading = env.begin(days) if days else env.reset(seed, scale=scale)
    if controller:
        controller.reset()
    decision = (controller and controller.decision) or scenario.decision
    for _ in range(round(scenario.episode / decision)):
        reading, _ = env.step(controller.act(env.city, reading) if controller else None, decision)
    m = env.sim.metrics()
    if m["dropped"].any():
        raise RuntimeError("vehicles were lost before an entry, delays would be too low")
    asked = m["entered"] + m["outside"]
    distance = m["distance"] / 1e5  # hundreds of km
    price = scenario.reward
    lost = price.vehicle * m["delay"] + price.outside * m["outside_time"] + price.walker * m["walk_wait"]
    return {
        "cost": lost / asked,  # what the learned controllers minimise
        "delay": (m["delay"] + m["outside_time"]) / asked,
        "stops": m["stops"] / asked,
        "wait_p95": m["wait_p95"],
        "walk_wait": m["walk_wait"] / np.maximum(1, m["walk_arrived"]),
        "walk_max": m["walk_max_wait"],
        "arrived": m["arrived"],
        "unfinished": m["inside"] + m["outside"],
        "forced": m["forced_changes"],
        "petrol": m["petrol"] / 32.2 / distance,
        "electricity": m["electricity"] / 3.6 / distance,
        "fast": m["crossed_fast"] / np.maximum(1, m["crossed"]) * 100,
    }


def twin_controllers(scenario: Scenario, file: Path, device: str | None = None) -> dict[str, Controller]:
    """A plan found on the digital twin, played with small corrections, then as the base of the planner."""
    streets = known_streets(scenario, device=device)
    plan = load_plan(file)[0].to(streets.plan.device)
    signals = scenario.environment(1, device).city.signals
    return {
        "twin": AssistedTimetable(plan, REFLEXES),
        "twin + planner": Planner(streets.following(plan, signals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="trained policy, as many as needed. Those of a same level are averaged",
    )
    parser.add_argument("--planner", action="store_true", help="add the predictive planner, on the plan of the city")
    parser.add_argument("--plan", type=Path, help="plan found by tempo-optimise, played alone and with the planner")
    parser.add_argument("--cities", type=int, default=20)
    parser.add_argument("--scale", type=float, nargs="+", default=[1.0], help="demand multipliers")
    parser.add_argument("--output", type=Path, help="HTML report")
    parser.add_argument("--device")
    args = parser.parse_args()
    scenario, _ = load(args.config)
    controllers: dict[str, list[Controller | None]] = {
        "fixed": [None],
        "actuated": [Actuated()],
        "max pressure": [MaxPressure()],
    }
    if scenario.rest:
        controllers["rest in red"] = [Actuated(rest=True)]
    if args.planner:
        controllers["planner"] = [Planner(known_streets(scenario, device=args.device))]
    if args.plan:
        controllers |= {name: [c] for name, c in twin_controllers(scenario, args.plan, args.device).items()}
    trained = [PolicyController.load(path, args.device or "cpu") for path in args.model]
    for level in LEVELS:
        if same := [c for c in trained if c.level == level]:
            controllers[level] = same
    results: Results = {}
    for scale in args.scale:
        results[scale] = {
            name: [run(scenario, c, cities=args.cities, scale=scale, device=args.device) for c in versions]
            for name, versions in controllers.items()
        }
        print(f"demand x{scale:g}\n{table(results[scale])}\n", flush=True)
    if args.output:
        write(args.output, results, Path(args.config).stem, scenario.episode)


if __name__ == "__main__":
    main()
