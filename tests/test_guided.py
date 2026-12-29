from dataclasses import replace

import torch
from test_planner import city, reading, streets  # noqa: F401

from tempo_engine.control import GuidedPlanner, Planner
from tempo_engine.control.learned import LocalPolicy, PolicyController, Relay
from tempo_engine.control.learned.guided import GuidedPolicy, by_order, routes
from tempo_engine.control.learned.observer import Observer

QUEUES = ([0, 0, 8, 0], [5, 2, 0, 9], [12, 3, 7, 1], [0, 6, 6, 0], [3, 0, 0, 4])


def test_without_training_it_decides_like_the_planner(city, streets):  # noqa: F811
    planner, guided = Planner(streets), GuidedPlanner(streets, GuidedPolicy(16))
    for queue in QUEUES * 4:
        assert guided.act(city, reading(queue)).equal(planner.act(city, reading(queue)))


def test_a_correction_changes_the_decision(city, streets):  # noqa: F811
    guided = GuidedPlanner(streets, GuidedPolicy(16))
    torch.nn.init.normal_(guided.policy.correction.weight, std=50.0)
    planner = Planner(streets)
    orders = [(guided.act(city, reading(q)), planner.act(city, reading(q))) for q in QUEUES * 4]
    assert any(not a.equal(b) for a, b in orders)


def test_a_saved_policy_is_the_same(city, streets, tmp_path):  # noqa: F811
    guided = GuidedPlanner(streets, GuidedPolicy(16, rounds=1))
    torch.nn.init.normal_(guided.policy.correction.weight)
    guided.save(tmp_path / "policy.pt")
    again = GuidedPlanner.load(tmp_path / "policy.pt", streets)
    for queue in QUEUES:
        assert guided.act(city, reading(queue)).equal(again.act(city, reading(queue)))


def test_one_city_can_start_again_alone(city, streets):  # noqa: F811
    def pair(queue):
        one = reading(queue)
        return type(one)(**{k: torch.cat([v, v]) for k, v in vars(one).items()})

    planner = Planner(streets)
    for queue in QUEUES:
        planner.act(city, pair(queue))
    planner.forget(torch.tensor([1]))
    memory = planner._memory
    assert memory.clock.flatten().tolist() == [25, 0]
    assert memory.release[0].sum() > 0 and memory.release[1].sum() == 0


def test_routes_look_downstream_then_upstream(city, streets):  # noqa: F811
    down, up = routes(city, streets)
    assert down[1].sum() == 0 and up[0].sum() == 0
    assert routes(city, replace(streets, flow=torch.ones(4)))[:, [0, 1], [1, 0]].tolist() == [[1, 0], [0, 1]]


def test_an_order_is_worth_its_best_schedule():
    score, order = torch.tensor([[[3.0, 5.0, 1.0]]]), torch.tensor([[[0, 1, 1]]])
    assert by_order(score, order, 3).tolist() == [[[3.0, 5.0, -torch.inf]]]


def test_an_informed_policy_sees_the_plan_and_the_room_left(city, streets):  # noqa: F811
    see = Observer(city, 1, 0, replace(streets, flow=torch.ones(4)))
    x = see(reading([0, 10, 0, 0]))  # lane 1 is the third approach, half full
    assert x.place[0, 2, 4] == 0.5 and x.place[0, 0, 5] == 0.5
    assert x.plan[0, 0].tolist() == [[1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1]]  # the plan changes after 45 s


def test_the_planner_takes_over_in_dense_traffic(city, streets):  # noqa: F811
    policy = LocalPolicy(8)
    torch.nn.init.normal_(policy.score.weight, std=50.0)
    streets = replace(streets, flow=torch.ones(4))  # a city without traffic has no reference
    for dense, alone in ((1e9, PolicyController(policy, streets)), (-1.0, Planner(streets))):
        relay = Relay(policy, streets, dense)
        for queue in QUEUES * 4:
            assert relay.act(city, reading(queue)).equal(alone.act(city, reading(queue)))
