"""Command line: searches the best constants of the planner, without any learning.

A fair opponent for the learned policy: if a few well chosen numbers did as well, learning would be useless.
Both see the same kind of days, those of the training.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from tempo_engine.control import Planner
from tempo_engine.control.planner import PlannerConfig

from .assess import play
from .guided import base
from .scenario import load
from .situations import Calendar, closable

TUNING_SEED = 600_000_000
RANGES = {  # constants whose best value is a matter of taste or of traffic, with the range to explore
    "crossing": (1.0, 5.0),
    "least": (1.0, 30.0),
    "margin": (0.005, 0.2),
    "stop": (0.03, 0.3),
    "walker": (0.25, 1.5),
    "blocking": (1.0, 10.0),
    "downstream": (0.3, 3.0),
    "saturation": (0.3, 0.45),
}


def draw(rng: np.random.Generator) -> PlannerConfig:
    """Every constant on a logarithmic scale."""
    return replace(PlannerConfig(), **{k: float(np.exp(rng.uniform(*np.log(r)))) for k, r in RANGES.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output", type=Path, help="JSON file with the best constants")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--tries", type=int, default=48)
    parser.add_argument("--finalists", type=int, default=8)
    parser.add_argument("--device")
    args = parser.parse_args()
    scenario, _ = load(args.config)
    sim = scenario.environment(1, "cpu").sim
    roads = closable(sim.compiled, sim.demand, scenario.situations.closed_flow)
    calendar = Calendar(scenario.situations, scenario.demand_range, roads, seed=TUNING_SEED)
    streets = base(scenario, args.plan, args.device)

    def cost(cfg: PlannerConfig, days: list) -> float:
        return float(np.mean(play(scenario, Planner(streets, cfg), days, args.device)["cost"]))

    rng = np.random.default_rng(0)
    # The finalists meet new days: the first ranking also rewards luck.
    tries = [PlannerConfig(), *(draw(rng) for _ in range(args.tries - 1))]
    for count, seed in ((64, TUNING_SEED), (256, TUNING_SEED + 1000)):
        days = calendar.draw(list(range(seed, seed + count)))
        costs = [cost(c, days) for c in tries]
        order = np.argsort(costs)[: args.finalists]
        print(f"{count} days, default {costs[0]:.1f}, best", [round(costs[i], 1) for i in order], flush=True)
        if count == 64:
            tries = [PlannerConfig(), *(tries[i] for i in order if i)]
    args.output.write_text(json.dumps(asdict(tries[int(np.argmin(costs))]), indent=1) + "\n")
    print(args.output.read_text())


if __name__ == "__main__":
    main()
