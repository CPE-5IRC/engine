import random

from tempo_training.experiments.density_trial import level
from tempo_training.learning.curriculum import make, plan, read, save, train

CHECKS = [*range(96, 800, 96), 800]


def setup(seed, d, episodes):

    d.mkdir(exist_ok=True, parents=True)
    data = plan()
    rng = random.Random(seed)
    batches = data["training"]
    rng.shuffle(batches)
    for batch in batches:
        rng.shuffle(batch)
    cfg = {
        "seed": seed,
        "training": batches[: (episodes - 16) // 4],
        "demo": data["demo"],
        "checkpoints": sorted({x for x in CHECKS if x < episodes} | {episodes}),
        "gps": [rng.randrange(5) * 25 for _ in range(800)],
        "priority": 45,
        "shared_walks": True,
    }
    file = d / "plan.json"
    if file.exists():
        if read(file) != cfg:
            raise ValueError("Incompatible plan in output folder")
    else:
        save(file, cfg)


def build(a, s):
    import torch

    torch.set_num_threads(1)
    if a in ("historic-gat", "historic-local"):
        from tempo_training.experiments.observation_trial import build as historic

        m = historic("gat" if a == "historic-gat" else "local")
        m.split_turns = True
        m.zone_weights = [1, 0, 0]
    elif a == "local4":
        from tempo_training.models.policy import Policy

        torch.manual_seed(s)
        m = Policy()
        m.split_turns = True
        m.zone_weights = [1, 0, 0]
    else:
        m = make(s)
    m.walk_priority_s = 45
    m.shared_walks = True
    m.ped_multiplier = {"gat2": 2, "blocked2": 2, "progressive": None}.get(a, 4)
    if a in ("blocked", "blocked2"):
        m.congestion = (0, 2)
    return m


def guide(m, p):
    m.guidance = {"percent": p, "seed": 6127, "margin_s": 15}


def fit(a, s, folder, episodes):
    setup(s, folder, episodes)
    gps = read(folder / "plan.json")["gps"]

    def configure(m, c, i, j):
        guide(m, gps[(12 + 4 * i if i else 0) + j])
        if a == "progressive":
            m.density_limits = {
                "limits": {"1": [26, 43, 59], "1.5": [35, 49, 73], "2.2": [41, 56, 80]}[
                    level(c)
                ],
                "base": 1,
                "cap": None,
            }

    return train(
        a,
        folder,
        walk_priority_s=45,
        seed=s,
        model=build(a, s),
        checks=read(folder / "plan.json")["checkpoints"],
        configure=configure,
    )
