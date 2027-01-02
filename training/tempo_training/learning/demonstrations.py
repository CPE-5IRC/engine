import torch

from tempo_training.learning.ppo import BATCH, scenario

TRAIN = (("isolated", 600), ("isolated", 1200), ("corridor", 900), ("grid", 1500))

TEST = [
    (kind, rate)
    for kind in ("isolated", "corridor", "grid")
    for rate in (600, 1200, 600, 1200)
]

BC_EPOCHS = 16


def suite(start, batches, seconds):
    return [
        scenario(start + i, kind, rate, seconds)
        for i, (kind, rate) in enumerate(TRAIN * batches)
    ]


def imitate(model, samples, epochs=BC_EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    history = []
    for _ in range(epochs):
        correct = 0
        total = 0.0
        for ids in torch.randperm(len(samples)).split(BATCH):
            states, labels = zip(*(samples[i] for i in ids.tolist()), strict=True)
            labels = torch.tensor(labels)
            dist, _ = model(states)
            loss = -dist.log_prob(labels).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            correct += int((dist.mode == labels).reshape(len(labels), -1).all(1).sum())
            total += loss.item() * len(labels)
        history.append(
            {"loss": total / len(samples), "online_accuracy": correct / len(samples)}
        )
    return history
