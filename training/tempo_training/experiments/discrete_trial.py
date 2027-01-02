from collections import deque
from copy import deepcopy

import torch
from torch import nn

from tempo_training.learning.ppo import GAMMA
from tempo_training.models.policy import Policy


class Q(Policy):
    action_values = True


class SAC(Policy):
    alpha = 0.02

    def __init__(self):
        super().__init__()
        self.q = nn.ModuleList([Q(), Q()])
        self.targets = deepcopy(self.q).requires_grad_(False)
        self.buffer = deque(maxlen=20000)

    @staticmethod
    def transitions(track, rewards, scale):
        end = len(rewards)
        successor = None
        for t, state, a, _, _ in reversed(track):
            ret = 0.0
            for r in reversed(rewards[t:end]):
                ret = r / scale + GAMMA * ret
            yield (
                state,
                a,
                ret,
                successor if successor is not None else state,
                (GAMMA ** (end - t) if successor is not None else 0.0),
            )
            successor, end = state, t

    def soft_value(self, states, critics):
        dist, _ = self(states)
        with torch.no_grad():
            q = torch.minimum(*(net(states) for net in critics))
        return (dist.probs * q).sum(1) + self.alpha * dist.entropy()

    def learn(self, opt, samples, rng, imitation):
        self.buffer.extend(samples)
        pool = list(self.buffer)
        for _ in range(max(8, (len(samples) + 31) // 32)):
            s, a, r, nxt, discount = zip(*rng.choices(pool, k=128), strict=True)
            with torch.no_grad():
                y = torch.tensor(r) + torch.tensor(discount) * self.soft_value(
                    nxt, self.targets
                )
            critic = sum(
                (net(s)[torch.arange(len(a)), torch.tensor(a)] - y).square().mean()
                for net in self.q
            )
            actor = -self.soft_value(s, self.q).mean()
            loss = actor + critic
            if imitation is not None:
                loss = loss + imitation(self)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for target, online in zip(
                    self.targets.parameters(), self.q.parameters(), strict=True
                ):
                    target.lerp_(online, 0.01)
        return {"actor": actor.item(), "critic": critic.item(), "replay": len(pool)}
