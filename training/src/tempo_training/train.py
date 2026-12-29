"""Command line: trains a policy and saves it with its settings and its log."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from tempo_engine.control import PolicyController
from tempo_engine.control.learned import LocalPolicy

from .guided import base
from .ppo import train
from .scenario import change, load


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output", type=Path, help="new folder for the results")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="replaces values of [ppo]")
    parser.add_argument("--plan", type=Path, help="plan of the city, for the policies that know it")
    parser.add_argument("--device", help="cpu or cuda:0, the best available by default")
    args = parser.parse_args()
    torch.set_num_threads(1)  # the networks are tiny, more threads only cost time
    scenario, cfg = load(args.config)
    cfg = change(cfg, args.set)
    args.output.mkdir(parents=True)
    shutil.copy(args.config, args.output / "config.toml")
    (args.output / "run.json").write_text(json.dumps(asdict(cfg), indent=1) + "\n")

    def keep(iteration: int, policy: LocalPolicy) -> None:
        if iteration % 50 == 0:
            PolicyController(policy).save(str(args.output / f"policy-{iteration}.pt"))

    with open(args.output / "log.jsonl", "w") as f:

        def log(row: dict) -> None:
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(" ".join(f"{k}={v}" for k, v in row.items()))

        streets = base(scenario, args.plan, args.device) if args.plan else None
        policy = train(scenario, cfg, streets, device=args.device, log=log, keep=keep)
    PolicyController(policy).save(str(args.output / "policy.pt"))


if __name__ == "__main__":
    main()
