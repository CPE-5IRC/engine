from dataclasses import replace

import numpy as np
import torch
from tempo_engine.control import GuidedPlanner, Planner

from tempo_training.evaluate import run
from tempo_training.guided import GuidedConfig, train
from tempo_training.scenario import Scenario, load
from tempo_training.situations import Calendar, Day, SituationConfig, levels
from tempo_training.streets import known_streets

SMALL = Scenario(grid={"rows": 1, "cols": 2}, episode=300.0, situations=SituationConfig(drift=0.4))


def test_a_drift_moves_the_traffic_without_changing_its_total():
    demand = SMALL.environment(1, "cpu").sim.demand
    entries = sorted(demand.entries)
    flow = np.array([demand.entries[e][0] for e in entries])
    level = levels(Day(3, scale=0.5, drift=0.4), entries, demand)
    assert level.std() > 0.05 and np.isclose((level * flow).sum(), 0.5 * flow.sum())
    assert np.allclose(levels(Day(3, scale=0.5), entries, demand), 0.5)


def test_streets_kept_for_the_test_are_never_closed_in_training():
    cfg, streets = SituationConfig(closure=1.0), [f"s{i}" for i in range(20)]
    seen, kept = (
        {d.closed for d in Calendar(cfg, (1, 1), streets, kept=k).draw(list(range(500)))} for k in (False, True)
    )
    assert len(seen) == 15 and len(kept) == 5 and not seen & kept


def test_training_is_reproducible_and_starts_as_the_planner():
    streets = known_streets(SMALL, days=1, device="cpu")
    cfg = GuidedConfig(cities=4, groups=2, iterations=2, horizon=40, hidden=16, minibatches=2)
    a, b = (train(SMALL, cfg, streets, device="cpu", log=lambda row: None) for _ in range(2))
    for x, y in zip(a.policy.parameters(), b.policy.parameters(), strict=True):
        assert x.equal(y)
    assert a.policy.correction.weight.abs().sum() > 0
    untrained = GuidedPlanner(streets, type(a.policy)(16))
    days = [Day(9, scale=1.0, drift=0.3), Day(10)]
    guided, planner = (run(SMALL, c, days=days, device="cpu") for c in (untrained, Planner(streets)))
    assert (guided["delay"] == planner["delay"]).all()


def test_a_city_that_restarts_forgets_its_closed_street():
    scenario = replace(load("configs/lyon6_changes.toml")[0], episode=60.0)
    env = scenario.environment(2, "cpu")
    street = env.sim.network.edges[40].id
    env.begin([Day(1, closed=street), Day(2)])
    assert env.sim._city.closed.numpy().sum(1).tolist() == [1, 0]
    env.begin([Day(3)], [0])
    assert env.sim._city.closed.numpy().sum() == 0
    assert torch.isfinite(env.load()).all()
