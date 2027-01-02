from tempo_training.learning.demonstrations import TEST
from tempo_training.learning.ppo import scenario


def demand(cfg, level):
    t = cfg["traffic"]
    t["pedestrians_per_hour"] = (
        120,
        t["vehicles_per_hour"] // 3,
        2 * t["vehicles_per_hour"] // 3,
    )[level]
    return cfg


def tests(start=23_000_000):
    return [
        demand(scenario(start + i, k, v, 300), level)
        for level in range(3)
        for i, (k, v) in enumerate(TEST)
    ]
