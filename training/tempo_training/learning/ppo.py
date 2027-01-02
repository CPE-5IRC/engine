import json
import math
from collections import defaultdict

import torch

from tempo_training.learning.rewards import (
    shape_congestion,
    weight_walk_cost,
    zone_returns,
)
from tempo_training.models.policy import encode

GAMMA = 0.5 ** (1 / 120)

TRACE = 0.97

CLIP = 0.2

LR = 0.001

EPOCHS = 4

BATCH = 128


def scenario(seed, kind, rate, seconds):
    city = {
        "topology": kind,
        "seed": seed,
        "signalized_ratio": 1,
        "pedestrian_crossings": True,
        "max_lanes": 1 if kind == "isolated" else 2,
    }
    if kind == "corridor":
        city.update(intersections=3, main_roads=1)
    if kind == "grid":
        city.update(cols=3, rows=2, main_roads=1, turning_lanes=True)
    return {
        "city": city,
        "traffic": {
            "seed": seed + 2000,
            "duration_s": seconds,
            "vehicles_per_hour": rate,
            "profile": "steady",
            "pedestrians_per_hour": 120,
        },
    }


def transitions(track, rewards, scale, *, trace=TRACE):
    """Semi-Markov GAE: include all locked seconds up to the next decision."""
    if not 0 <= trace <= 1:
        raise ValueError("GAE lambda must be between zero and one")
    end = len(rewards)
    next_value = adv = 0.0
    result = []
    for t, state, action, logp, value in reversed(track):
        dt = end - t
        assert dt > 0
        discounted = 0.0
        for r in reversed(rewards[t:end]):
            discounted = r / scale + GAMMA * discounted
        delta = discounted + GAMMA**dt * next_value - value
        adv = delta + (GAMMA * trace) ** dt * adv
        result.append((state, action, logp, adv, adv + value))
        end, next_value = t, value
    return result


def send(proc, data):
    proc.stdin.write(json.dumps(data, allow_nan=False) + "\n")
    proc.stdin.flush()


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("City bridge exited unexpectedly")
    return json.loads(line)


def discounted_returns(rewards, scale):
    """Reward to go at each second, including seconds without decisions."""
    targets = [0.0] * len(rewards)
    remaining = 0.0
    for t in reversed(range(len(rewards))):
        remaining = rewards[t] / scale + GAMMA * remaining
        targets[t] = remaining
    return targets


@torch.no_grad()
def episode(
    proc, policy, cfg, mode, *, demo_returns=False, teacher=None, objective="standard"
):
    if objective not in ("standard", "pedestrian", "long_wait") or (
        objective != "standard" and mode != "train"
    ):
        raise ValueError("Invalid training objective")
    if teacher is not None and mode != "demo":
        raise ValueError("Teacher only allowed for demonstrations")
    if demo_returns and mode != "demo":
        raise ValueError("Only demonstrations have teacher returns")
    times = []
    weights = getattr(policy, "zone_weights", None) if mode == "train" else None
    threshold = getattr(policy, "ped_threshold", None) if weights is not None else None
    dual = getattr(policy, "dual", None) if weights is not None else None
    multiplier = (
        getattr(policy, "ped_multiplier", None) if weights is not None else None
    )
    walk_costs = []
    limits = getattr(policy, "density_limits", None) if mode == "train" else None
    if limits is not None and multiplier is not None:
        raise ValueError("Choose only one pedestrian reward")
    collect_walk = multiplier is not None or limits is not None
    if collect_walk and list(weights) != [1, 0, 0]:
        raise ValueError("Pedestrian multiplier requires local credit")
    waits = []
    overdue = []
    local = []
    outside = []
    congestion = getattr(policy, "congestion", None) if weights is not None else None
    scores = []
    central = mode == "train" and getattr(policy, "central", False)
    regional = getattr(policy, "regional", False)
    send(
        proc,
        {
            "scenario": cfg,
            "walk_priority_s": getattr(policy, "walk_priority_s", None),
            "shared_walks": getattr(policy, "shared_walks", True),
            "guidance": getattr(policy, "guidance", None),
            "split_turns": getattr(policy, "split_turns", False),
            "seed": cfg["city"]["seed"],
            "reference": mode == "actuated",
            "demo": mode == "demo" and teacher is None,
            "neighbors": getattr(policy, "neighbors", False)
            or getattr(teacher, "neighbors", False),
            "central": central,
            "regional": regional,
            "objective": objective,
            "zonal": weights is not None,
            "congestion": congestion is not None,
            "ped_threshold": threshold,
            "ped_wait": dual is not None,
            "walk_cost": collect_walk,
            "density_limits": limits,
            "emissions": mode in ("evaluation", "actuated")
            and getattr(policy, "emissions", False),
            "audit_calls": getattr(policy, "audit_calls", False),
            "audit_crossings": mode in ("evaluation", "actuated")
            and getattr(policy, "audit_crossings", False),
        },
    )
    meta = receive(proc)
    if getattr(policy, "split_turns", False) and not meta.get("split_turns"):
        raise ValueError("Missing signal correction")
    if regional:
        from tempo_training.models.regional_policy import RegionLayout

        layout = RegionLayout(meta, cfg["city"]["seed"])
        meta["zones"] = layout.zones
    tracks = defaultdict(list)
    history = defaultdict(list)
    samples = []
    rewards = []
    while True:
        packet = receive(proc)
        rewards.extend(packet["rewards"])
        if weights is not None:
            local.extend(packet["local"])
            outside.extend(packet["outside"])
        if congestion is not None:
            scores.extend(packet["congestion"])
        if threshold:
            overdue.extend(packet["overdue"])
        if dual is not None:
            waits.extend(packet["ped_wait"])
        if collect_walk:
            walk_costs.extend(packet["walk_cost"])
        if mode != "actuated" and packet["t"] != len(rewards):
            raise ValueError("Missing or repeated reward")
        if "metrics" in packet:
            break
        rows = packet["rows"]
        if regional:
            keys, states = layout.encode(rows, packet["locked"])
            if mode == "demo":
                labels = layout.labels(keys, packet["teacher"])
                samples.extend(zip(states, labels, strict=True))
                times.extend([packet["t"]] * len(states))
                continue
            dist, values = policy(states)
            actions = dist.sample() if mode == "train" else dist.mode
            chosen = actions.tolist()
            send(proc, layout.unpack(keys, chosen, rows))
            for key, state, a, lp, v in zip(
                keys,
                states,
                chosen,
                dist.log_prob(actions).tolist(),
                values.tolist(),
                strict=True,
            ):
                tracks[key].append((packet["t"], state, a, lp, v))
            continue
        encoder = getattr(policy, "encode", encode)
        if hasattr(policy, "temporal"):
            states = [
                policy.temporal(row, packet["t"], history[key])
                for key, row in rows.items()
            ]
        elif teacher is not None and not getattr(policy, "neighbors", False):
            states = [encoder({**row, "neighbors": []}) for row in rows.values()]
        else:
            states = [encoder(row) for row in rows.values()]
        if central:
            snapshot = torch.tensor(packet["network"], dtype=torch.float32)
            states = [(*state, snapshot) for state in states]
        if mode == "demo":
            labels = (
                packet["teacher"]
                if teacher is None
                else {key: teacher.choose(row) for key, row in rows.items()}
            )
            for key, state in zip(rows, states, strict=True):
                label = labels[key]
                if not state[2][label]:
                    raise ValueError("Teacher chose illegal action")
                samples.append((state, label))
                if demo_returns:
                    times.append(packet["t"])
            if teacher is not None:
                send(proc, labels)
            continue
        dist, values = policy(states)
        actions = dist.sample() if mode == "train" else dist.probs.argmax(1)
        send(proc, dict(zip(rows, actions.tolist(), strict=True)))
        for key, state, a, lp, v in zip(
            rows,
            states,
            actions.tolist(),
            dist.log_prob(actions).tolist(),
            values.tolist(),
            strict=True,
        ):
            tracks[key].append((packet["t"], state, a, lp, v))
    stats = packet["metrics"]
    reward = stats["reward"]
    if "call_audit" in packet:
        stats["call_audit"] = packet["call_audit"]
    expected = reward["return"]
    if objective == "pedestrian":
        expected -= 2 * (
            reward["pedestrians"]["system_s"] + reward["pedestrians"]["extra_cost"]
        )
    elif objective == "long_wait":
        expected -= 2 * (
            reward["vehicles"]["extra_cost"] + reward["pedestrians"]["extra_cost"]
        )
    if objective != "standard":
        stats.update(objective=objective, training_return=expected)
    if mode != "actuated" and not math.isclose(sum(rewards), expected, abs_tol=1e-6):
        raise ValueError("Inconsistent episode return")
    valid = not (
        stats["reward"]["truncated"] or stats["collisions"] or stats["teleports"]
    )
    if demo_returns:
        targets = discounted_returns(rewards, 1000 * meta["agents"])
        samples = (
            [
                (state, label, targets[t])
                for (state, label), t in zip(samples, times, strict=True)
            ]
            if valid
            else []
        )
    if mode == "train" and valid:
        streams = (
            zone_returns(rewards, local, meta["adjacent"], weights, outside)
            if weights is not None
            else None
        )
        if weights is not None:
            stats["unassigned_cost"] = -sum(outside)
        if congestion is not None:
            stats.update(shape_congestion(streams, scores, congestion))
        if limits is not None:
            if len(walk_costs) != len(rewards):
                raise ValueError("Missing pedestrian adjustments")
            for t, frame in enumerate(walk_costs):
                for key in streams:
                    streams[key][t] += frame[key]
            stats["density_limits"] = limits
        if multiplier is not None:
            stats.update(
                weight_walk_cost(
                    streams,
                    walk_costs,
                    reward,
                    multiplier,
                    stats.get("unassigned_walk_cost", 0.0),
                )
            )
        if regional:
            streams = layout.returns(streams)
        if dual is not None:
            if sum(sum(w.values()) for w in waits) != reward["pedestrians"]["wait_s"]:
                raise ValueError("Pedestrian wait attribution mismatch")
            for key, stream in streams.items():
                streams[key] = [
                    r - dual * w[key] for r, w in zip(stream, waits, strict=True)
                ]
        if threshold:
            for key, stream in streams.items():
                streams[key] = [
                    value - counts[key]
                    for value, counts in zip(stream, overdue, strict=True)
                ]
            stats["overdue_call_seconds"] = sum(sum(row.values()) for row in overdue)
        for key, track in tracks.items():
            build = getattr(policy, "transitions", transitions)
            if streams is None:
                samples.extend(build(track, rewards, 1000 * meta["agents"]))
            else:
                samples.extend(build(track, streams[key], 1000))
    return samples, dict(
        mode=mode,
        config=cfg,
        meta=meta,
        valid=valid,
        decisions=len(samples) if mode == "demo" else sum(map(len, tracks.values())),
        **stats,
    )


def optimize(
    model, optimizer, samples, *, target_kl=None, log_kl=False, imitation=None
):
    if target_kl is not None and (not math.isfinite(target_kl) or target_kl <= 0):
        raise ValueError("Invalid KL target")
    if not samples:
        raise ValueError("No complete trajectories")
    states, actions, old, adv, returns = zip(*samples, strict=True)
    actions = torch.tensor(actions)
    old = torch.tensor(old)
    adv = torch.tensor(adv)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    returns = torch.tensor(returns)
    logs = []
    divergences = []
    if log_kl or target_kl is not None:
        with torch.no_grad():
            reference = model(states)[0]
    # Draw all permutations even when stopping early to keep paired RNG streams aligned.
    permutations = [torch.randperm(len(samples)) for _ in range(EPOCHS)]
    for order in permutations:
        for ids in order.split(BATCH):
            dist, value = model([states[i] for i in ids.tolist()])
            ratio = (dist.log_prob(actions[ids]) - old[ids]).exp()
            actor = -torch.minimum(
                ratio * adv[ids], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[ids]
            ).mean()
            critic = (value - returns[ids]).square().mean()
            entropy = dist.entropy().mean()
            optimizer.zero_grad()
            loss = actor + 0.5 * critic - 0.01 * entropy
            if imitation is not None:
                loss = loss + imitation(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.5, error_if_nonfinite=True
            )
            optimizer.step()
            logs.append([actor.item(), critic.item(), entropy.item()])
        if log_kl or target_kl is not None:
            with torch.no_grad():
                kl = (
                    torch.distributions.kl_divergence(reference, model(states)[0])
                    .mean()
                    .item()
                )
            if not math.isfinite(kl):
                raise ValueError("Non-finite policy divergence")
            divergences.append(kl)
            if target_kl is not None and kl >= target_kl:
                break
    stats = dict(
        zip(
            ("actor", "critic", "entropy"),
            torch.tensor(logs).mean(0).tolist(),
            strict=True,
        )
    )
    if divergences:
        stats.update(kl_by_epoch=divergences, early_stop=len(divergences) < EPOCHS)
    return stats
