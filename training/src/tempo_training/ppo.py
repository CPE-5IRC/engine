"""PPO with one policy shared by every junction. The critic sees the true load, the actor never does.

Every level trains the same way. Those that forecast also learn from the counts that followed.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import torch
from tempo_engine.control import LEVELS, Reading
from tempo_engine.control.learned import Features, LocalPolicy, Observer
from tempo_engine.control.learned.predictive import BIN, BINS, usual
from tempo_engine.control.planner import PlanMap
from torch import Tensor, nn
from torch.distributions import Categorical

from .scenario import PPOConfig, Scenario
from .situations import Days


class Critic(nn.Module):
    """Value of a junction, from the true load around it. Its scale follows the returns."""

    INPUTS = 11

    def __init__(self, hidden: int, more: int = 0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.INPUTS + more, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("spread", torch.ones(()))

    def forward(self, state: Tensor) -> Tensor:
        return self.net(state).squeeze(-1) * self.spread + self.mean

    def follow(self, target: Tensor, rate: float) -> None:
        self.mean.lerp_(target.mean(), rate)
        self.spread.lerp_(target.std(), rate)

    @staticmethod
    def state(load: Tensor, reading: Reading, signals: Tensor, near: Tensor) -> Tensor:
        city = load.mean(1, keepdim=True).expand(-1, len(signals), -1)
        own = load[:, signals]
        signal = torch.stack([reading.phase_time[:, signals] / 30, reading.changing[:, signals].float()], -1)
        return torch.cat([torch.log1p(torch.cat([own, near @ own, city], -1)), signal], -1)


def arrivals(count: Tensor, cut: Tensor) -> tuple[Tensor, Tensor]:
    """Vehicles that came in each interval after each decision, ``[T, B, N, BINS]``, and which ones are known.

    ``count[T, B, N]`` never decreases in an episode, ``cut[T, B]`` marks the last decision of one.
    """
    steps = len(count)
    episode = torch.cat([torch.zeros_like(cut[:1]), cut.cumsum(0)[:-1]])
    came = torch.zeros(*count.shape, BINS, device=count.device)
    known = torch.zeros_like(came, dtype=torch.bool)
    for b in range(BINS):
        start, end = b * BIN, (b + 1) * BIN
        came[: steps - end, ..., b] = count[end:] - count[start : steps - BIN]
        known[: steps - end, ..., b] = (episode[end:] == episode[: steps - end]).unsqueeze(-1)
    return came, known


def forecast_skill(forecast: Tensor, trend: Tensor, came: Tensor, known: Tensor) -> float:
    """Share of the squared error of the usual flow that the forecast removes. 0 is no better, 1 is perfect."""
    error, reference = ((guess - came)[known].square().mean() for guess in (forecast, usual(trend)))
    return 1 - (error / reference).item()


def advantages(reward: Tensor, value: Tensor, future: Tensor, cut: Tensor, gamma: float, gae: float) -> Tensor:
    """How much better than expected each step went, ``[T, B, J]`` (Schulman et al., 2016)."""
    out, last = torch.zeros_like(reward), torch.zeros_like(future)
    for t in reversed(range(len(reward))):
        ahead = future if t == len(reward) - 1 else value[t + 1]
        delta = reward[t] + gamma * ahead * (1 - cut[t]) - value[t]
        out[t] = last = delta + gamma * gae * (1 - cut[t]) * last
    return out


def clipped_gain(logp: Tensor, before: Tensor, advantage: Tensor, clip: float) -> Tensor:
    ratio = (logp - before).exp()
    return torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def train(
    scenario: Scenario,
    cfg: PPOConfig,
    streets: PlanMap | None = None,
    *,
    device: str | None = None,
    log: Callable[[dict], None] = print,
    keep: Callable[[int, LocalPolicy], None] = lambda iteration, policy: None,
) -> LocalPolicy:
    torch.manual_seed(cfg.seed)
    env = scenario.environment(cfg.cities, device)
    city, dev = env.city, env.city.lanes.device
    actor, critic = LEVELS[cfg.level](cfg.hidden).to(dev), Critic(cfg.hidden).to(dev)
    observer = Observer(city, cfg.cities, actor.memory, streets, scenario.decision)
    params = [*actor.parameters(), *critic.parameters()]
    optimiser = torch.optim.Adam(params, cfg.learning_rate, eps=1e-5)
    everyone, near = torch.arange(len(city.phase_mask), device=dev), city.adjacency
    days = Days(scenario, env, cfg.seed)
    reading = env.begin(days(cfg.cities))
    x = observer(reading)
    # Cities restart in groups, at different times: a batch always mixes calm and busy periods.
    clock = torch.arange(cfg.cities) % cfg.groups * scenario.decisions // cfg.groups

    for iteration in range(cfg.iterations):
        started = time.perf_counter()
        for group in optimiser.param_groups:
            group["lr"] = cfg.learning_rate * (1 - (1 - cfg.final_rate) * iteration / cfg.iterations)
        batch: dict[str, list] = {k: [] for k in ("x", "count", "state", "action", "logp", "value", "reward", "cut")}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                count = observer.arrived
                state = critic.state(env.load(), reading, everyone, near)
                choice = Categorical(logits=actor(city, x)[0], validate_args=False)
                action = choice.sample()
                reading, reward = env.step(action)
                value = critic(state)
                clock += 1
                ended = (clock >= scenario.decisions).nonzero().flatten()
                cut = torch.zeros_like(reward)
                if len(ended):
                    # The episode is cut, not finished: the value of the last state replaces the future.
                    last = critic(critic.state(env.load(), reading, everyone, near))
                    reward[ended] += cfg.gamma * last[ended]
                    cut[ended] = 1.0
                    reading = env.begin(days(len(ended)), ended.tolist())
                    clock[ended] = 0
                    observer.reset(ended.to(dev))
                row = (x, count, state, action, choice.log_prob(action), value, reward, cut)
                for key, item in zip(batch, row, strict=True):
                    batch[key].append(item)
                x = observer(reading)
            future = critic(critic.state(env.load(), reading, everyone, near))

        seen = Features.cat(batch["x"])
        reward, value, cut = (torch.stack(batch[k]) for k in ("reward", "value", "cut"))
        came, known = (part.flatten(0, 1) for part in arrivals(torch.stack(batch["count"]), cut[..., 0]))
        advantage = advantages(reward, value, future, cut, cfg.gamma, cfg.gae)
        target = (advantage + value).flatten(0, 1)
        advantage = advantage.flatten(0, 1)
        state, action, logp = (torch.cat(batch[k]) for k in ("state", "action", "logp"))
        free = seen.allowed.sum(-1) > 1  # steps where the agent really chose
        critic.follow(target, 1.0 if iteration == 0 else 0.05)
        advantage = (advantage - advantage[free].mean()) / (advantage[free].std() + 1e-6)

        for _ in range(cfg.epochs):
            for rows in torch.randperm(len(action), device=dev).chunk(cfg.minibatches):
                part = seen[rows]
                logits, forecast = actor(city, part)
                choice = Categorical(logits=logits, validate_args=False)
                chose = free[rows] / free[rows].sum().clamp(min=1)
                gain = clipped_gain(choice.log_prob(action[rows]), logp[rows], advantage[rows], cfg.clip)
                entropy = (choice.entropy() * chose).sum()
                policy_loss = -(gain * chose).sum() - cfg.entropy * entropy
                value_loss = ((critic(state[rows]) - target[rows]) / critic.spread).square().mean()
                loss = policy_loss + cfg.value_weight * value_loss
                if forecast is not None:
                    error = nn.functional.poisson_nll_loss(forecast, came[rows], log_input=False, reduction="none")
                    loss = loss + cfg.forecast_weight * error[known[rows]].mean()
                    skill = forecast_skill(forecast.detach(), part.trend, came[rows], known[rows])
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, cfg.max_grad)
                optimiser.step()

        extra = {"forecast_skill": round(skill, 3)} if forecast is not None else {}
        log({
            "iteration": iteration + 1,
            "reward": round(reward.mean().item(), 4),
            "value_loss": round(value_loss.item(), 4),
            "entropy": round(entropy.item(), 3),
            "decisions_per_s": round(action.numel() / (time.perf_counter() - started)),
            **extra,
        })  # fmt: skip
        keep(iteration + 1, actor)
    return actor
