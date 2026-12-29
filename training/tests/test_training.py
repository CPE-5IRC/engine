import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch
import warp as wp
from tempo_engine.control import LEVELS, Actuated, PolicyController
from tempo_sim.core.types import STOPPED
from tempo_sim.viewer import write

from tempo_training.evaluate import run
from tempo_training.ppo import arrivals, forecast_skill, train
from tempo_training.replay import record
from tempo_training.report import gap
from tempo_training.scenario import PPOConfig, Scenario
from tempo_training.streets import known_streets

wp.config.quiet = True
SMALL = Scenario(episode=120.0)
PAIR = replace(SMALL, grid={"rows": 1, "cols": 2})


def test_city_map_describes_the_network():
    env = Scenario(grid={"rows": 1, "cols": 2, "protected_left": True}).environment(1)
    city = env.city
    assert city.lanes.shape == (2, 8) and city.phase_mask.all()
    # Every lane is served by some phase, and each lane leads somewhere.
    assert (city.serves_lane.sum(1) > 0).all() and (city.after[..., 0] >= 0).all()
    assert city.neighbours.tolist() == [[0, 1], [1, 0]]


def test_reading_is_not_overwritten_by_the_next_step():
    env = SMALL.environment(2)
    first = env.reset(1)
    for _ in range(12):
        first, _ = env.step(first.phase)
    kept = first.stopped.clone(), first.phase_time.clone()
    env.step(first.phase)
    assert first.stopped.equal(kept[0]) and first.phase_time.equal(kept[1])


def test_reward_is_the_true_load():
    env = SMALL.environment(2)
    env.reset(1)
    for _ in range(12):
        _, reward = env.step(torch.zeros(2, 1, dtype=torch.long))
    assert reward.shape == (2, 1) and (reward < 0).all()
    lanes = [i for i, (edge, _) in enumerate(env.sim.network.lanes) if edge.startswith("in:")]
    for city in range(2):
        s = env.sim.snapshot(city)
        halted = ((s["speed"] < STOPPED) & np.isin(s["element"], lanes)).sum()
        assert halted - 1 <= env.load()[city, 0, 0] <= np.isin(s["element"], lanes).sum() + 1  # one may be inside


def test_the_reward_adds_up_to_the_measured_delay():
    env = SMALL.environment(4)
    env.reset(2)
    paid = sum(-env.step(None, 0.5)[1].sum().item() for _ in range(600)) * SMALL.reward.scale * 0.5
    m = env.sim.metrics()
    price = SMALL.reward
    lost = m["delay"] * price.vehicle + m["outside_time"] * price.outside + m["walk_wait"] * price.walker
    assert paid == pytest.approx(lost.sum(), rel=0.1)


@pytest.mark.parametrize("level", LEVELS)
def test_training_is_reproducible_and_gives_a_usable_policy(level):
    cfg = PPOConfig(level=level, cities=4, iterations=2, horizon=16, hidden=16)
    streets = known_streets(PAIR, days=1, device="cpu")
    a, b = (train(PAIR, cfg, streets, device="cpu", log=lambda row: None) for _ in range(2))
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        assert x.equal(y)
    result = run(PAIR, PolicyController(a, streets), cities=2, device="cpu")
    assert (result["arrived"] + result["unfinished"] > 0).all()


def test_forecast_targets_stop_at_the_end_of_an_episode():
    count = torch.arange(20.0).view(20, 1, 1)
    cut = torch.zeros(20, 1)
    count[10:] -= 10  # a new episode starts at 10
    cut[9] = 1
    came, known = arrivals(count, cut)
    assert (came[known] == 3).all()
    assert known[:, 0, 0, 0].nonzero().flatten().tolist() == [*range(7), *range(10, 17)]
    assert known[:, 0, 0, 3].sum() == 0
    trend = torch.full((20, 1, 1), 0.5)
    assert forecast_skill(came, trend, came, known) == 1


def test_resting_in_red_is_an_option_of_the_scenario():
    scenario = Scenario(vehicles=(60.0,), walkers=5.0, episode=900.0, rest=True)
    awake, asleep = (run(scenario, c, cities=8) for c in (Actuated(), Actuated(rest=True)))
    assert asleep["fast"].mean() < awake["fast"].mean()


def test_controllers_face_the_same_demand():
    fixed, actuated = (run(SMALL, c, cities=3) for c in (None, Actuated()))
    assert (fixed["arrived"] + fixed["unfinished"] == actuated["arrived"] + actuated["unfinished"]).all()


def test_the_engine_does_not_need_the_simulation():
    code = "import sys, tempo_engine.control; sys.exit(any(m in sys.modules for m in ('tempo_sim', 'warp')))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_report_compares_with_the_first_controller():
    fixed = {"delay": np.array([10.0, 20, 30])}
    runs = {"fixed": [fixed], "rl": [{"delay": fixed["delay"] - 2}, {"delay": fixed["delay"] - 6}]}
    change, spread, each = gap(runs, "rl")
    assert (change, spread, each) == (pytest.approx(-20), pytest.approx(0), pytest.approx([-10, -30]))
    assert gap(runs, "fixed")[0] == 0


def test_a_recording_follows_the_evaluation(tmp_path):
    recorder = record(SMALL, Actuated(), "a", start=20.0, duration=100.0)
    assert len(recorder.pack()["vehicles"]) == 100
    assert recorder.sim.metrics()["delay"][0] == pytest.approx(record(SMALL, Actuated(), "b", start=120.0, duration=0.0)
                                                              .sim.metrics()["delay"][0])  # fmt: skip
    write(tmp_path / "replay.html", [recorder], "Test")
    assert "{{" not in (tmp_path / "replay.html").read_text()


def test_the_streets_of_a_city_are_known_from_its_past_days():
    scenario = Scenario(grid={"rows": 1, "cols": 2}, episode=600.0)
    streets = known_streets(scenario, days=1, scale=1.0, device="cpu")
    out = torch.zeros(len(streets.flow)).index_add_(0, streets.links[0], streets.share)
    assert (out <= 1 + 1e-5).all() and out.max() > 0.1  # some vehicles leave the city
    first = scenario.environment(1).read().phase[0]
    assert streets.wanted(torch.zeros(1))[:, 0].tolist() == first.tolist()
