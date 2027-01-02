import torch


def update(model, opt, samples):
    states, actions, _, adv, targets = zip(*samples, strict=True)
    adv = torch.tensor(adv)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    dist, values = model(states)
    actor = -(dist.log_prob(torch.tensor(actions)) * adv).mean()
    critic = (values - torch.tensor(targets)).square().mean()
    entropy = dist.entropy().mean()
    opt.zero_grad()
    (actor + 0.5 * critic - 0.01 * entropy).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    opt.step()
    return {"actor": actor.item(), "critic": critic.item(), "entropy": entropy.item()}
