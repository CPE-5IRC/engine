import torch
from torch import nn
from torch.distributions import Categorical

from tempo_training.learning.ppo import GAMMA
from tempo_training.models.policy import Policy


class DoubleDQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Policy()
        self.epsilon = 0.0

    def q(self, states):
        # Dueling decomposition, initialized from the teacher clone.
        dist, value = self.net(states)
        legal = dist.logits.isfinite()
        mean = dist.logits.masked_fill(~legal, 0).sum(1) / legal.sum(1)
        return value[:, None] + 0.02 * (dist.logits - mean[:, None])

    def forward(self, states):
        q = self.q(states)
        legal = q.isfinite().float()
        probs = self.epsilon * legal / legal.sum(1, keepdim=True)
        probs.scatter_add_(
            1, q.argmax(1, keepdim=True), q.new_full((len(states), 1), 1 - self.epsilon)
        )
        return Categorical(probs=probs), q.max(1).values

    @staticmethod
    def transitions(track, rewards, scale):
        end = len(rewards)
        following = None
        for t, state, action, _, _ in reversed(track):
            reward = 0.0
            for r in reversed(rewards[t:end]):
                reward = r / scale + GAMMA * reward
            yield state, action, reward, GAMMA ** (end - t), following
            following, end = state, t


def learn(model, target, optimizer, batch):
    states, actions, rewards, discounts, following = zip(*batch, strict=True)
    expected = torch.tensor(rewards)
    ids = [i for i, s in enumerate(following) if s is not None]
    with torch.no_grad():
        if ids:
            future = [following[i] for i in ids]
            best = model.q(future).argmax(1, keepdim=True)
            estimate = target.q(future).gather(1, best).flatten()
            expected[ids] += torch.tensor(discounts)[ids] * estimate
    predicted = model.q(states).gather(1, torch.tensor(actions)[:, None]).flatten()
    loss = nn.functional.smooth_l1_loss(predicted, expected)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


class Pressure:
    """Detector pressure proxy with waiting priority and a pedestrian call weight."""

    neighbors = True

    @staticmethod
    def encode(obs):
        return obs

    @staticmethod
    def choose(obs):
        mask = obs["action_mask"]
        downstream = {
            m["road"]: m["presence_10s"] or 0
            for m in obs["neighbors"]
            if m["kind"] == "downstream"
        }
        scores = {}
        overdue = []
        for i, s in enumerate(obs["services"]):
            current = obs["mode"] == "green" and obs["service"] == i
            action = 0 if current else i + 2
            if not mask[action] or not (s["pending"] or current):
                continue
            if not current and s["waiting_s"] >= 45:
                overdue.append((s["waiting_s"], action))
            pressure = 2 * sum(s["crossings"])
            for lane in obs["lanes"]:
                if lane["service"] != i:
                    continue
                exits = lane["outgoing"]
                blocked = sum(downstream.get(e, 0) for e in exits) / len(exits)
                pressure += lane["estimated_vehicles"] - 3 * blocked
            scores[action] = pressure + s["waiting_s"] / 15 + 0.5 * current
        if overdue:
            return max(overdue)[1]
        if scores:
            return max(scores, key=scores.get)
        return next(i for i, ok in enumerate(mask) if ok)

    def __call__(self, states):
        choices = torch.tensor([self.choose(s) for s in states])
        n = max(len(s["action_mask"]) for s in states)
        return Categorical(
            probs=nn.functional.one_hot(choices, n).float()
        ), torch.zeros(len(states))
