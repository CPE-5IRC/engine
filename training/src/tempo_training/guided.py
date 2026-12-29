"""Command line: trains the policy that corrects the planner, on days that differ from the known one.

PPO, with one policy shared by every junction with signals. The critic sees the true state of the city,
the policy only sees what its sensors, its forecast and its neighbours say.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tempo_engine.control import GuidedPlanner, Reading
from tempo_engine.control.learned.guided import JUNCTION_FEATURES, Choice, GuidedPolicy
from tempo_engine.control.planner import Options, PlanMap, PlannerConfig, best, by_order
from tempo_engine.control.timetable import load as load_plan
from torch import Tensor, nn
from torch.distributions import Categorical

from .ppo import Critic, advantages, clipped_gain
from .scenario import Scenario, change, load
from .situations import Days
from .streets import known_streets


@dataclass(frozen=True)
class GuidedConfig:
    rounds: int = 2  # exchanges between neighbours before each decision, 0 for none
    cities: int = 64
    groups: int = 16  # sets of cities whose days end together
    iterations: int = 300
    horizon: int = 64  # decisions per iteration
    epochs: int = 3
    minibatches: int = 4
    learning_rate: float = 5e-4  # falls to zero in a straight line
    gamma: float = 0.99  # 8 min ahead, the planner stops at 90 s
    gae: float = 0.95
    clip: float = 0.15
    calm: float = 1.5  # how much calm days are weighted up, 0 to count every second the same
    trust: float = 0.0  # price of moving away from the planner, so that only useful corrections remain
    max_grad: float = 0.5
    hidden: int = 64
    sharpness: float = 4.0  # how rarely training tries something else than the planner
    seed: int = 0


def train(
    scenario: Scenario,
    cfg: GuidedConfig,
    streets: PlanMap,
    settings: PlannerConfig | None = None,
    *,
    device: str | None = None,
    log: Callable[[dict], None] = print,
    keep: Callable[[int, GuidedPlanner], None] = lambda iteration, planner: None,
) -> GuidedPlanner:
    torch.manual_seed(cfg.seed)
    env = scenario.environment(cfg.cities, device)
    city, dev = env.city, env.city.lanes.device
    signals = city.signals
    policy, critic = GuidedPolicy(cfg.hidden, cfg.rounds).to(dev), Critic(cfg.hidden, JUNCTION_FEATURES).to(dev)
    planner = GuidedPlanner(streets.to(dev), policy, settings, cfg.sharpness)
    near = planner.near(city)
    params = [*policy.parameters(), *critic.parameters()]
    optimiser = torch.optim.Adam(params, cfg.learning_rate, eps=1e-5)

    days = Days(scenario, env, cfg.seed)
    decisions = round(scenario.episode / planner.decision)
    phases = city.phase_mask.shape[1]
    weight = torch.ones(cfg.cities, 1, device=dev)

    def begin(cities: list[int]) -> Reading:
        drawn = days(len(cities))
        # A heavy day costs far more: without a weight, it would decide alone what is learned.
        weight[cities, 0] = torch.tensor([d.scale**-cfg.calm for d in drawn], device=dev)
        return env.begin(drawn, cities)

    def look(reading: Reading) -> tuple[Options, Choice, Tensor]:
        options = planner.propose(city, reading)
        x = planner.look(city, reading, options)
        return options, x, torch.cat([critic.state(env.load(), reading, signals, near.mean(0)), x.junctions], -1)

    # Cities restart in groups, at different times: a batch always mixes calm and busy periods.
    clock = torch.arange(cfg.cities) % cfg.groups * decisions // cfg.groups
    with torch.no_grad():
        reading = begin(list(range(cfg.cities)))
        options, x, state = look(reading)

    for iteration in range(cfg.iterations):
        started = time.perf_counter()
        for group in optimiser.param_groups:
            group["lr"] = cfg.learning_rate * (1 - iteration / cfg.iterations)
        batch: dict[str, list] = {k: [] for k in ("x", "state", "action", "logp", "value", "reward", "cut")}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                score, value = policy(near, x), critic(state)
                choice = Categorical(logits=by_order(score, x.order, phases), validate_args=False)
                action = choice.sample()
                orders = planner.commit(city, reading, options, best(score, x.order, action))
                reading, reward = env.step(orders, planner.decision)
                reward = reward[:, signals] * weight
                clock += 1
                ended = (clock >= decisions).nonzero().flatten()
                cut = torch.zeros_like(reward)
                if len(ended):
                    # The day is cut, not finished: the value of its last known state replaces the future.
                    reward[ended] += cfg.gamma * value[ended]
                    cut[ended] = 1.0
                    reading = begin(ended.tolist())
                    planner.forget(ended.to(dev))
                    clock[ended] = 0
                row = (x, state, action, choice.log_prob(action), value, reward, cut)
                for key, item in zip(batch, row, strict=True):
                    batch[key].append(item)
                options, x, state = look(reading)
            future = critic(state)

        seen, states = Choice.cat(batch["x"]), torch.cat(batch["state"])
        reward, value, cut = (torch.stack(batch[k]) for k in ("reward", "value", "cut"))
        advantage = advantages(reward, value, future, cut, cfg.gamma, cfg.gae)
        target = (advantage + value).flatten(0, 1)
        critic.follow(target, 1.0 if iteration == 0 else 0.05)
        advantage = advantage.flatten(0, 1)
        action, logp = torch.cat(batch["action"]), torch.cat(batch["logp"])
        prior = by_order(seen.prior, seen.order, phases)
        free = prior.isfinite().sum(-1) > 1  # steps where the junction really had a choice
        advantage = (advantage - advantage[free].mean()) / (advantage[free].std() + 1e-6)

        for _ in range(cfg.epochs):
            for rows in torch.randperm(len(action), device=dev).chunk(cfg.minibatches):
                part = seen[rows]
                logits = by_order(policy(near, part), part.order, phases)
                choice = Categorical(logits=logits, validate_args=False)
                chose = free[rows] / free[rows].sum().clamp(min=1)
                gain = clipped_gain(choice.log_prob(action[rows]), logp[rows], advantage[rows], cfg.clip)
                away = choice.logits - prior[rows].log_softmax(-1)
                moved = (choice.probs * away.masked_fill(logits.isinf(), 0.0)).sum(-1)
                error = (critic(states[rows]) - target[rows]) / critic.spread
                loss = ((cfg.trust * moved - gain) * chose).sum() + 0.5 * error.square().mean()
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, cfg.max_grad)
                optimiser.step()
        with torch.no_grad():
            other = prior[rows].argmax(-1) != logits.argmax(-1)
            log({
                "iteration": iteration + 1,
                "reward": round(reward.mean().item(), 4),
                "explained": round(1 - (error.var() * critic.spread**2 / target[rows].var()).item(), 3),
                "changed": round((other * chose).sum().item(), 4),  # orders that differ from the planner
                "kl": round(((logp[rows] - choice.log_prob(action[rows])) * chose).sum().item(), 5),
                "seconds": round(time.perf_counter() - started, 2),
            })  # fmt: skip
        keep(iteration + 1, planner)
    return planner


def base(scenario: Scenario, plan: Path | None, device: str | None = None) -> PlanMap:
    """Streets as the city knows them, with the plan found on the twin when there is one."""
    streets = known_streets(scenario, device=device)
    if plan is None:
        return streets
    signals = scenario.environment(1, device).city.signals
    return streets.following(load_plan(plan)[0].to(streets.plan.device), signals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output", type=Path, help="new folder for the results")
    parser.add_argument("--plan", type=Path, help="plan found by tempo-optimise, the one of the city by default")
    parser.add_argument("--planner", type=Path, help="JSON file of the settings of the planner to correct")
    parser.add_argument("--device", help="cpu or cuda:0, the best available by default")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="replaces values of [guided]")
    args = parser.parse_args()
    scenario, _ = load(args.config)
    with open(args.config, "rb") as f:
        cfg = change(GuidedConfig(**tomllib.load(f).get("guided", {})), args.set)
    settings = PlannerConfig(**json.loads(args.planner.read_text())) if args.planner else None
    args.output.mkdir(parents=True)
    shutil.copy(args.config, args.output / "config.toml")
    (args.output / "run.json").write_text(json.dumps(asdict(cfg), indent=1) + "\n")

    def keep(iteration: int, planner: GuidedPlanner) -> None:
        if iteration % 50 == 0:
            planner.save(args.output / f"policy-{iteration}.pt")

    with open(args.output / "log.jsonl", "w") as f:

        def log(row: dict) -> None:
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

        streets = base(scenario, args.plan, args.device)
        planner = train(scenario, cfg, streets, settings, device=args.device, log=log, keep=keep)
        planner.save(args.output / "policy.pt")


if __name__ == "__main__":
    main()
