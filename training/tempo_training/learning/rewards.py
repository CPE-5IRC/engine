"""Local credit assignment and training penalties. Evaluation keeps the common cost."""

import math


def zone_returns(rewards, local, adjacent, weights, outside=None):
    """Keep the original per-intersection scale. Neighbors are distinct one-hop signals."""
    a, b, c = weights
    if not adjacent or min(weights) < 0 or not math.isclose(a + b + c, 1):
        raise ValueError("Invalid zone configuration")
    streams = {k: [] for k in adjacent}
    if outside is None:
        outside = [0.0] * len(rewards)
    for r, values, unassigned in zip(rewards, local, outside, strict=True):
        if values.keys() != adjacent.keys() or not math.isclose(
            sum(values.values()) + unassigned, r, abs_tol=1e-7
        ):
            raise ValueError("Missing or duplicated cost")
        for key, neighbors in adjacent.items():
            own = values[key]
            near = (
                sum(values[n] for n in neighbors) / len(neighbors) if neighbors else own
            )
            streams[key].append(a * own + b * near + c * r / len(adjacent))
    return streams


def weight_walk_cost(streams, frames, reward, coefficient, unassigned=0.0):
    walkers = reward["pedestrians"]
    n = walkers["requested"]
    if coefficient == "dynamic":
        coefficient = (
            min(5, max(1, 0.75 * reward["vehicles"]["requested"] / n)) if n else 1
        )
    if not 1 <= coefficient <= 5:
        raise ValueError("Invalid pedestrian multiplier")
    total = walkers["system_s"] + walkers["extra_cost"] - unassigned
    if any(len(s) != len(frames) for s in streams.values()) or not math.isclose(
        sum(sum(f.values()) for f in frames), total, abs_tol=1e-7
    ):
        raise ValueError("Pedestrian ledger mismatch")
    for t, frame in enumerate(frames):
        for key, cost in frame.items():
            streams[key][t] -= (coefficient - 1) * cost
    return {"ped_multiplier": coefficient, "added_walk_cost": (coefficient - 1) * total}


def shape_congestion(streams, scores, coefficients):
    a, b = coefficients
    if not all(math.isfinite(x) and x >= 0 for x in coefficients):
        raise ValueError("Invalid congestion penalty")
    sat = blocked = 0.0
    if any(len(s) != len(scores) for s in streams.values()):
        raise ValueError("Missing congestion samples")
    for t, frame in enumerate(scores):
        for node, (pressure, blocked_lanes) in frame.items():
            streams[node][t] -= a * pressure + b * blocked_lanes
            sat += pressure
            blocked += blocked_lanes
    return {
        "saturation_units": sat,
        "blocked_lane_s": blocked,
        "congestion_penalty": a * sat + b * blocked,
    }
