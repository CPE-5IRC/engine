import torch

from tempo_training.learning.ppo import BATCH

VALUE_EPOCHS = 16


def fit_value(model, examples):
    params = tuple(model.value.parameters())
    opt = torch.optim.Adam(params, lr=0.003)
    model.zero_grad(set_to_none=True)
    for _ in range(VALUE_EPOCHS):
        for ids in torch.randperm(len(examples)).split(BATCH):
            states, _, targets = zip(*(examples[i] for i in ids.tolist()), strict=True)
            loss = (model(states)[1] - torch.tensor(targets)).square().mean()
            opt.zero_grad()
            loss.backward(inputs=params)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
    opt.zero_grad()


@torch.no_grad()
def mse(model, examples):
    states, _, targets = zip(*examples, strict=True)
    return (model(states)[1] - torch.tensor(targets)).square().mean().item()


def imitation_loss(examples, rng, step, total):
    weight = 1 - (step - 1) / (total - 1)
    if weight == 0:
        return None

    def loss(model):
        states, actions, _ = zip(*rng.choices(examples, k=BATCH), strict=True)
        return -weight * model(states)[0].log_prob(torch.tensor(actions)).mean()

    return loss
