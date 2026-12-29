"""Records the fixed plan and a controller on the same traffic, to watch them side by side."""

from __future__ import annotations

import argparse
from pathlib import Path

from tempo_engine.control import Controller, MaxPressure
from tempo_sim.viewer import Recorder, write

from .assess import relayed, trained
from .evaluate import TEST_SEED, twin_controllers
from .guided import base
from .scenario import Scenario, load


def record(
    scenario: Scenario,
    controller: Controller | None,
    label: str,
    *,
    seed: int = TEST_SEED,
    scale: float = 1.0,
    start: float = 0.0,
    duration: float = 600.0,
    device: str | None = None,
) -> Recorder:
    """Records one city every second, from ``start`` and for ``duration`` seconds."""
    env = scenario.environment(1, device)
    recorder = Recorder(env.sim, label)
    reading, time, tick = env.reset(seed, scale=scale), 0.0, 1.0
    if controller:
        controller.reset()
    decision = (controller and controller.decision) or scenario.decision
    while time < start + duration:
        orders = controller.act(env.city, reading) if controller else None
        if time < start:
            reading, _ = env.step(orders, decision)
        else:
            for _ in range(round(decision / tick)):
                reading, _ = env.step(orders, tick)
                recorder.capture()
        time += decision
    return recorder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output", help="HTML file")
    parser.add_argument("--model", help="trained policy, played with --plan when it corrects the planner")
    parser.add_argument("--relay", help="same, with the planner in dense traffic")
    parser.add_argument("--plan", type=Path, help="plan found by tempo-optimise, played by the planner")
    parser.add_argument("--title", default="TEMPO")
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--scale", type=float, default=1.0, help="demand multiplier")
    parser.add_argument("--start", type=float, default=1200.0, help="s, simulated before the recording")
    parser.add_argument("--duration", type=float, default=600.0, help="s")
    parser.add_argument("--device")
    args = parser.parse_args()
    scenario, _ = load(args.config)
    if args.relay:
        label, other = "RL et planificateur", relayed(args.relay, base(scenario, args.plan, args.device))
    elif args.model:
        label, other = "RL", trained(args.model, base(scenario, args.plan, args.device))
    elif args.plan:
        label, other = "Jumeau et planificateur", twin_controllers(scenario, args.plan, args.device)["twin + planner"]
    else:
        label, other = "Max pressure", MaxPressure()
    options = {k: getattr(args, k) for k in ("seed", "scale", "start", "duration", "device")}
    recorders = [
        record(scenario, None, "Plan fixe", **options),
        record(scenario, other, label, **options),
    ]
    note = (
        f"Même trafic des deux côtés, à {args.scale * 100:.0f} % de la demande de référence, graine {args.seed}. "
        "Les véhicules à l’arrêt comprennent ceux qui attendent d’entrer dans le quartier."
    )
    write(args.output, recorders, args.title, note)


if __name__ == "__main__":
    main()
