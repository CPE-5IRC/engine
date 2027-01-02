import json
import random
import subprocess
from time import monotonic, sleep

from tempo_training.paths import PYTHON, ROOT, read

ARMS = ("loops", "queue", "intent")

CHECKS = (192, 384, 576, 768, 800)

SEED = 6127


def publish(temp, path):
    # Windows readers may briefly hold the target without FILE_SHARE_DELETE.
    deadline = monotonic() + 30
    delay = 0.02
    while True:
        try:
            return temp.replace(path)
        except PermissionError:
            if monotonic() >= deadline:
                raise
            sleep(delay)
            delay = min(1, delay * 2)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    publish(temp, path)


def metro(seed, cols, rows, kind, factor, duration, ratio):
    city = {
        "topology": "metropolis",
        "seed": seed,
        "cols": cols,
        "rows": rows,
        "signalized_ratio": ratio,
        "min_road_length": 90,
        "max_road_length": 190,
        "pedestrian_crossings": True,
    }
    traffic = {
        "seed": seed + 10000,
        "duration_s": duration,
        "profile": "morning",
        "zone_seed": seed,
        "vehicles_per_hour": round(240 * (cols + rows) * factor),
        "pedestrians_per_hour": 20 * cols * rows,
    }
    if kind == 1:
        city["river"] = True
    if kind == 2:
        city["interchanges"] = 2 if cols < 7 else 3
        traffic.update(profile="steady", axis_share=0.25)
    return {"city": city, "traffic": traffic}


def plan():
    from tempo_training.learning.demonstrations import suite

    old = read(ROOT / "configs/batches.json")
    rng = random.Random(SEED)
    train = []
    for i, batch in enumerate(old[:196]):
        typ = i % 3
        cols = (5 if typ == 2 else 3) + rng.randrange(2)
        city = metro(
            638000000 + i,
            cols,
            3 + rng.randrange(2),
            typ,
            rng.choice((1, 1.5, 2.2)),
            180,
            round(rng.uniform(0.4, 0.68), 2),
        )
        # 638000181 fails SUMO phase compilation on ebend1_d2r2.
        # Replace only geometry for the whole paired batch, before any update.
        if i == 181:
            city["city"]["seed"] += 1000
        train.append(rng.sample(batch, 3) + [city])
    validation = [
        metro(639000000 + i, 5, 4, i % 3, 1.5 if i < 3 else 2.2, 360, 0.55)
        for i in range(6)
    ]
    test = [
        metro(640000000 + i, 5 + i // 3, 4 + i // 3, i % 3, x, 600, 0.55)
        for x in (1, 1.5, 2.2)
        for i in range(9)
    ]
    demo = suite(13_000_000, 4, 180)
    assert len(demo) + sum(map(len, train)) == 800
    seen = set()
    for group in (demo, [c for batch in train for c in batch], validation, test):
        ids = {c["city"]["seed"] for c in group}
        assert not ids & seen
        seen.update(ids)
    return {
        "seed": SEED,
        "demo": demo,
        "training": train,
        "validation": validation,
        "test": test,
        "checkpoints": list(CHECKS),
    }


def make(seed=SEED):
    import torch

    from tempo_training.models.graph_policy import GraphPolicy
    from tempo_training.models.policy import Policy

    class Trial(GraphPolicy):
        @staticmethod
        def encode(obs):
            rows, context, mask, edges = GraphPolicy.encode(obs)
            extra = [[0.0] * 6 for _ in rows]
            for lane in obs["lanes"]:
                a = extra[lane["service"]]
                values = lane["extra"]
                a[0] += values[0]
                for i in range(1, 5):
                    a[i] = max(a[i], values[i])
                a[5] += values[5]
            return (
                torch.cat((rows, torch.tensor(extra, dtype=rows.dtype)), dim=1),
                context,
                mask,
                edges,
            )

    torch.manual_seed(seed)
    m = Trial(Policy(), True)
    base = m.service[0]
    layer = torch.nn.Linear(24, 32)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :18].copy_(base.weight)
        layer.bias.copy_(base.bias)
    m.service[0] = layer
    m.split_turns = True
    m.zone_weights = [1, 0, 0]
    m.ped_multiplier = 4
    return m


def child(arm):
    return subprocess.Popen(
        [PYTHON, "-u", "-m", "tempo_training.learning.sensors", arm],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )


def train(
    arm,
    folder,
    thresholds=None,
    walk_priority_s=None,
    *,
    seed=SEED,
    model=None,
    checks=CHECKS,
    configure=None,
):
    import torch

    from tempo_training.learning.critic import imitation_loss
    from tempo_training.learning.demonstrations import imitate
    from tempo_training.learning.ppo import LR, episode, optimize

    torch.set_num_threads(1)
    cfg = read(folder / "plan.json")
    path = folder / arm
    path.mkdir(exist_ok=True)
    start = monotonic()
    model = make(seed) if model is None else model
    rng = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    if thresholds is not None:
        model.ped_multiplier = None
    with child(
        arm if thresholds is None and walk_priority_s is None else "loops"
    ) as proc:
        demos = []
        files = list(path.glob("step-*.pt"))
        if (path / "latest.pt").exists():
            files.append(path / "latest.pt")
        first = 0
        if files:
            state = max(
                (torch.load(p, weights_only=True) for p in files),
                key=lambda d: d["update"],
            )
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            first = state["update"]
            rng.setstate(state["rng"])
        if first < 96:
            for j, c in enumerate(cfg["demo"]):
                if configure:
                    configure(model, c, 0, j)
                samples, row = episode(proc, model, c, "demo", demo_returns=True)
                assert row["valid"]
                demos += samples
        if not files:
            save(path / "imitate.json", imitate(model, [(s, a) for s, a, _ in demos]))
        model.walk_priority_s = walk_priority_s
        for i, cases in enumerate(cfg["training"], 1):
            if i <= first:
                continue
            batch = []
            episodes = []
            for j, c in enumerate(cases):
                torch.manual_seed(seed + 4 * i + j)
                if configure:
                    configure(model, c, i, j)
                if thresholds is not None:
                    model.density_limits = thresholds[i - 1][j]
                samples, row = episode(proc, model, c, "train")
                episodes.append(row)
                if row["valid"]:
                    batch += samples
            aux = imitation_loss(demos, rng, i, 96) if i <= 96 else None
            stats = optimize(model, opt, batch, target_kl=0.01, imitation=aux)
            n = 16 + 4 * i
            save(
                path / f"update-{i:03}.json",
                dict(episodes=episodes, samples=len(batch), **stats),
            )
            tmp = path / "model.tmp"
            torch.save(
                {
                    "arm": arm,
                    "seed": seed,
                    "episodes": n,
                    "update": i,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": rng.getstate(),
                },
                tmp,
            )
            publish(tmp, path / f"step-{n}.pt" if n in checks else path / "latest.pt")
            save(
                path / "progress.json",
                {
                    "episodes": n,
                    "elapsed": round(monotonic() - start),
                    "samples": len(batch),
                },
            )
            if i % 20 == 0 or n in checks:
                print(arm, n, round(monotonic() - start), flush=True)
    return arm
