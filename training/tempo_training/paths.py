import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SIM = ROOT.parents[1] / "simulation"

PYTHON = SIM / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

OUT = ROOT / "runs"

WEIGHTS = ROOT / "models/ppo-gat-ped4-aval-800.pt"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def output_key(weights):
    """Distinguish equal episode numbers trained with different seeds."""
    path = weights.resolve()
    if path.is_relative_to(OUT):
        return path.relative_to(OUT).with_suffix("")
    return Path(path.parent.name) / path.stem
