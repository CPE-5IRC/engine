"""Standalone day replay with independent gzip chunks for seeking without a server."""

import base64
import gzip
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tempo_training.learning.campaign import build, guide, read, save
from tempo_training.paths import OUT, PYTHON, ROOT, SIM, WEIGHTS, output_key

SEED = 741000031

SHORT = os.environ.get("TEMPO_DEMO") == "1"

DAY = 300 if SHORT else 4800

RATE = int(os.environ.get("TEMPO_DAY_RATE", "3900"))

CHECKPOINT = Path(os.environ.get("TEMPO_WEIGHTS", WEIGHTS))
DEST = OUT / ("demo" if SHORT else f"day-{SEED}-{RATE}") / output_key(CHECKPOINT)


def short_case():
    from tempo_training.learning.curriculum import metro

    return metro(SEED, 5, 4, 0, 1.5, 300, 0.65)


def plan():
    if SHORT:
        return short_case()
    windows = []
    for i in range(96):
        hour = (i + 0.5) / 4
        strength = math.exp(-0.5 * ((hour - 13) / 4.2) ** 2)
        b = math.tanh((13 - hour) / 3)
        windows.append(
            {
                "until_s": (i + 1) * 50,
                "factor": 0.06 + strength,
                "od": [
                    [0, 20, round(25 + 17 * b)],
                    [20, 0, 10],
                    [round(25 - 17 * b), 10, 0],
                ],
            }
        )
    return {
        "city": {
            "topology": "metropolis",
            "seed": SEED,
            "cols": 13,
            "rows": 10,
            "signalized_ratio": 0.62,
            "min_road_length": 105,
            "max_road_length": 205,
            "pedestrian_crossings": True,
            "interchanges": 5,
            "max_lanes": 3,
        },
        "traffic": {
            "seed": SEED + 10000,
            "zone_seed": SEED,
            "duration_s": DAY,
            "vehicles_per_hour": RATE,
            "pedestrians_per_hour": 1800,
            "profile": "custom",
            "windows": windows,
        },
    }


class Sink:
    def __init__(self, folder):
        self.folder = folder
        self.buffer = []
        self.totals = []

    def start(self, data):
        save(self.folder / "map.json", data)

    def flush(self):
        if self.buffer:
            (self.folder / f"{(len(self.totals) - 1) // 50}.gz").write_bytes(
                gzip.compress(
                    json.dumps(self.buffer, separators=(",", ":")).encode(),
                    compresslevel=2,
                )
            )
            self.buffer = []

    def add(self, t, cars, people, states):
        assert len(self.totals) == t
        self.totals.append([len(cars), sum(v[4] for v in cars), len(people)])
        self.buffer.append([cars, people, states])
        if len(self.buffer) == 50:
            self.flush()
            if t % 500 == 499:
                print(
                    self.folder.name,
                    t + 1,
                    self.totals[-1],
                    file=sys.stderr,
                    flush=True,
                )

    def finish(self, t, states):
        self.add(t, [], [], states)
        self.flush()
        save(self.folder / "series.json", self.totals)


def worker(folder):
    sys.path.insert(0, str(SIM))
    from tempo_simulator import demand

    from tempo_training.learning import sensors as gat_inputs_bridge
    from tempo_training.replay import capture as priority_replay

    class District(demand.District):
        def __init__(self, *args):
            super().__init__(*args)
            # Use surface streets for homes and workplaces. Ramps stay routable.
            self.groups = [
                [
                    pair
                    for pair in group
                    if not any(
                        node.getID().endswith(("on", "off"))
                        for node in (pair[0].getFromNode(), pair[0].getToNode())
                    )
                ]
                for group in self.groups
            ]

    if not SHORT:
        demand.District = District
    import xml.etree.ElementTree as ET

    original = demand.pedestrians

    def walkers(*args, **kwargs):
        people, long = original(*args, **kwargs)
        factors = [w["factor"] for w in plan()["traffic"]["windows"]]
        total = sum(factors)
        for p in people:
            u = int(p.get("depart")) / DAY * total
            for i, f in enumerate(factors):
                if u < f:
                    p.set("depart", str(int((i + u / f) * 50)))
                    break
                u -= f
        return people, long

    if not SHORT:
        demand.pedestrians = walkers
    bridge = gat_inputs_bridge.training_bridge
    generate = bridge.generate

    def create(cfg, path):
        result = generate(cfg, path)
        routes = ET.parse(path / "traffic.rou.xml")
        save(
            folder / "departures.json",
            {
                tag: [float(e.get("depart")) for e in routes.findall(tag)]
                for tag in ("vehicle", "person")
            },
        )
        return result

    bridge.generate = create
    priority_replay.capture(Sink(folder))


def run(name):
    import torch

    from tempo_training.learning.ppo import episode

    folder = DEST / name
    folder.mkdir(exist_ok=True, parents=True)
    state = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    m = build(state["arm"], state["seed"])
    m.audit_crossings = m.emissions = True
    guide(m, 50)
    if name == "gat":
        m.load_state_dict(state["model"])
    with subprocess.Popen(
        [PYTHON, "-u", "-m", "tempo_training.replay.day", "worker", name],
        cwd=ROOT,
        text=True,
        encoding="utf8",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        _, r = episode(proc, m, plan(), "evaluation" if name == "gat" else "actuated")
        save(folder / "metrics.json", r)
        print(name, r["valid"], r["reward"]["vehicles"], flush=True)


def pack_chunk(path):
    dest = path.with_suffix(".delta")
    if not dest.exists() or dest.stat().st_mtime < path.stat().st_mtime:
        frames = json.loads(gzip.decompress(path.read_bytes()))
        encoded = []
        previous = {}
        for cars, people, lights in frames:
            current = {v[0]: v for v in cars}
            changes = [v for v in cars if previous.get(v[0]) != v]
            encoded.append(
                [changes, people, lights, list(previous.keys() - current.keys())]
            )
            previous = current
        dest.write_bytes(
            gzip.compress(
                json.dumps(encoded, separators=(",", ":")).encode(), compresslevel=5
            )
        )
    return base64.b64encode(dest.read_bytes()).decode()


def package():
    from tempo_training.evaluation.metrics import metrics

    meta = {"day": DAY, "seed": SEED, "departures": read(DEST / "gat/departures.json")}
    assert meta["departures"] == read(DEST / "ref/departures.json")
    assert read(DEST / "gat/map.json") == read(DEST / "ref/map.json")
    for a in ("gat", "ref"):
        r = read(DEST / a / "metrics.json")
        assert r["config"] == plan()
        assert r["internal_lanes_locked"]
        series = read(DEST / a / "series.json")
        assert len(series) == r["duration_s"] + 1
        stats = metrics([r])
        unfinished = r["reward"]["vehicles"]["unfinished"]
        if not r["valid"]:
            series.pop()
            stats.update(
                cars=r["reward"]["vehicles"]["requested"],
                people=r["reward"]["pedestrians"]["requested"],
            )
        with ProcessPoolExecutor(6) as pool:
            chunks = list(
                pool.map(
                    pack_chunk,
                    [DEST / a / f"{i}.gz" for i in range((len(series) + 49) // 50)],
                )
            )
        meta[a] = {
            "stats": stats,
            "alerts": r["clearance_alerts"],
            "unfinished": unfinished,
            "series": series,
            "chunks": chunks,
        }
    html = (Path(__file__).with_name("day.html")).read_text(encoding="utf-8-sig")
    import torch

    state = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    labels = {
        "local4": "PPO local ×4",
        "gat4": "PPO + GAT ×4",
        "blocked": "PPO + GAT ×4 · aval",
        "blocked2": "PPO + GAT ×2 · aval",
        "gat2": "PPO + GAT ×2",
        "progressive": "PPO + GAT progressif",
        "historic-gat": "PPO + GAT historique",
        "historic-local": "PPO local historique",
    }
    html = html.replace("__LABEL__", labels[state["arm"]]).replace(
        "__TRAINING__", f"{int(state['seed'])} · {int(state['episodes'])}"
    )
    if SHORT:
        html = (
            html.replace("24 h ramenées à 80 min de trafic", "5 min de trafic")
            .replace(" · 5 échangeurs", "")
            .replace("Heure du scénario", "Temps simulé")
        )
        for button in ("ring", "incident", "peak", "center", "jam"):
            html = html.replace(f'id="{button}"', f'id="{button}" hidden')
    (DEST / "index.html").write_text(
        html.replace("__MAP__", (DEST / "gat/map.json").read_text()).replace(
            "__DATA__", json.dumps(meta, separators=(",", ":"))
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    if "worker" in sys.argv:
        worker(DEST / sys.argv[-1])
    elif "package" in sys.argv:
        package()
    else:
        os.environ.update(
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
        )
        DEST.mkdir(exist_ok=True, parents=True)
        save(DEST / "scenario.json", plan())
        with ProcessPoolExecutor(2) as pool:
            list(pool.map(run, ["gat", "ref"]))

        package()
        print(DEST / "index.html")
