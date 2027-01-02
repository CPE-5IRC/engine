"""Run from engine/training with the sibling simulation checkout."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from tempo_training.paths import OUT, PYTHON, ROOT, WEIGHTS


def main():
    parser = argparse.ArgumentParser(description="Tempo / SUMO")
    commands = parser.add_subparsers(dest="cmd", required=True)
    demo = commands.add_parser("demo", help="Five-minute scenario, HTML replay")
    day = commands.add_parser("day", help="Compressed day, HTML replay")
    day.add_argument("--rate", type=int, default=3900)
    for cmd in (demo, day):
        cmd.add_argument("--weights", type=Path, default=WEIGHTS)
    train = commands.add_parser("train")
    train.add_argument(
        "--arm",
        choices=["gat4", "gat2", "blocked", "blocked2", "local4", "progressive"],
        default="blocked",
    )
    train.add_argument("--episodes", type=int, default=20)
    train.add_argument("--seed", type=int, default=208101)
    ev = commands.add_parser("evaluate")
    ev.add_argument("--weights", type=Path, default=WEIGHTS)
    ev.add_argument(
        "--split", choices=["demo", "validation", "test", "fresh"], default="demo"
    )
    args = parser.parse_args()
    if not PYTHON.is_file():
        parser.error("Run uv sync --locked in the sibling simulation repository first.")
    os.environ.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    if args.cmd in ("demo", "day"):
        os.environ["TEMPO_WEIGHTS"] = str(args.weights.resolve())
        os.environ["TEMPO_DEMO"] = str(int(args.cmd == "demo"))
        os.environ["TEMPO_DAY_RATE"] = str(getattr(args, "rate", 3900))
        subprocess.run(
            [sys.executable, "-m", "tempo_training.replay.day"], cwd=ROOT, check=True
        )
    elif args.cmd == "train":
        from tempo_training.learning.campaign import fit

        if not 20 <= args.episodes <= 800 or args.episodes % 4:
            parser.error(
                "Use a multiple of 4 from 20 to 800 (16 demonstrations included)"
            )
        folder = OUT / f"train-{args.seed}-{args.episodes}"
        fit(args.arm, args.seed, folder, args.episodes)
        print(folder / args.arm / f"step-{args.episodes}.pt")
    else:
        from tempo_training.evaluation.compare import evaluate

        evaluate(args.weights, args.split)


if __name__ == "__main__":
    main()
