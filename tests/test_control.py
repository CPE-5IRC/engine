import pytest
import torch

from tempo_engine.control import LEVELS, Actuated, CityMap, MaxPressure, PolicyController, Reading
from tempo_engine.control.learned import CommunicatingPolicy, LocalPolicy, Observer, PredictivePolicy
from tempo_engine.control.learned.predictive import usual


@pytest.fixture
def city() -> CityMap:
    """Two junctions: one with two phases and two lanes, one with three phases and three lanes."""
    return CityMap(
        lanes=torch.tensor([[0, 1, -1], [2, 3, 4]]),
        walks=torch.tensor([[0], [-1]]),
        after=torch.tensor([[[2], [5], [-1]], [[5], [5], [5]]]),
        serves_lane=torch.tensor([[[1.0, 0, 0], [0, 1, 0], [0, 0, 0]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]]),
        serves_walk=torch.tensor([[[1.0], [0], [0]], [[0], [0], [0]]]),
        phase_mask=torch.tensor([[True, True, False], [True, True, True]]),
        neighbours=torch.tensor([[0, 1]]),
    )


def reading(**changes) -> Reading:
    values = dict(
        stopped=torch.zeros(1, 6),
        moving=torch.zeros(1, 6),
        next_arrival=torch.full((1, 6), 1e6),
        fastest=torch.zeros(1, 6),
        passages=torch.zeros(1, 6, 3, dtype=torch.int32),
        age=torch.zeros(1, 6),
        walkers=torch.zeros(1, 1),
        walk_wait=torch.zeros(1, 1),
        phase=torch.zeros(1, 2, dtype=torch.long),
        phase_time=torch.full((1, 2), 10.0),
        changing=torch.zeros(1, 2, dtype=torch.bool),
        allowed=torch.tensor([[[True, True, False], [True, True, True]]]),
    )
    return Reading(**(values | changes))


def test_actuated_extends_then_skips_empty_phases(city):
    queue = torch.tensor([[0.0, 0, 0, 0, 3, 0]])
    assert Actuated().act(city, reading(stopped=queue)).tolist() == [[0, 2]]
    arriving = torch.full((1, 6), 1e6)
    arriving[0, 2] = 1.0
    assert Actuated().act(city, reading(stopped=queue, next_arrival=arriving)).tolist() == [[0, 0]]
    long = reading(stopped=queue, next_arrival=arriving, phase_time=torch.full((1, 2), 50.0))
    assert Actuated().act(city, long).tolist() == [[0, 2]]


def test_max_pressure_looks_after_the_junction(city):
    queue = torch.tensor([[6.0, 5, 0, 0, 0, 0]])
    away = reading(stopped=queue, phase=torch.tensor([[1, 0]]))
    assert MaxPressure(switch_margin=0).act(city, away)[0, 0] == 0
    blocked = reading(stopped=torch.tensor([[6.0, 5, 4, 0, 0, 0]]), phase=torch.tensor([[1, 0]]))
    assert MaxPressure(switch_margin=0).act(city, blocked)[0, 0] == 1


@pytest.mark.parametrize(
    "controller", [Actuated(), MaxPressure(), *(PolicyController(kind(8)) for kind in LEVELS.values())]
)
def test_refused_phases_are_never_asked(city, controller):
    only = torch.tensor([[[False, True, False], [False, False, True]]])
    now = torch.tensor([[1, 2]])
    r = reading(stopped=torch.rand(1, 6) * 10, allowed=only, phase=now, phase_time=torch.full((1, 2), 99.0))
    assert controller.act(city, r).tolist() == [[1, 2]]


def look(city, policy, *readings):
    """What the policy sees after several readings."""
    observer = Observer(city, 1, policy.memory)
    return [observer(r) for r in readings][-1]


@pytest.mark.parametrize("kind", LEVELS.values())
def test_policy_ignores_padding_and_lane_order(city, kind):
    policy = kind(16)
    for p in policy.parameters():  # also the weights that start at zero
        torch.nn.init.normal_(p, std=0.2)
    r = reading(stopped=torch.rand(1, 6) * 10, moving=torch.rand(1, 6) * 5)
    logits, _ = policy(city, look(city, policy, r))
    order = [2, 0, 1]
    shuffled = CityMap(city.lanes[:, order], city.walks, city.after[:, order], city.serves_lane[..., order],
                       city.serves_walk, city.phase_mask, city.neighbours)  # fmt: skip
    torch.testing.assert_close(policy(shuffled, look(shuffled, policy, r))[0], logits)


@pytest.mark.parametrize("kind", LEVELS.values())
def test_policy_survives_a_round_trip(city, tmp_path, kind):
    controller = PolicyController(kind(16))
    controller.save(tmp_path / "p.pt")
    r, loaded = reading(stopped=torch.rand(1, 6) * 10), PolicyController.load(tmp_path / "p.pt")
    assert type(loaded.policy) is kind and loaded.act(city, r).equal(controller.act(city, r))


def test_lanes_are_linked_across_junctions(city):
    start, end = city.links
    lane, _, _ = city.approaches
    assert [(lane[a].item(), lane[b].item()) for a, b in zip(start, end, strict=True)] == [(0, 2)]


def test_only_the_communicating_level_reacts_to_the_neighbour(city):
    """Lane 2 of the second junction fills up, does the first junction notice?"""
    calm, busy = reading(), reading(stopped=torch.tensor([[0.0, 0, 9, 0, 0, 0]]))
    for kind in (LocalPolicy, PredictivePolicy, CommunicatingPolicy):
        policy = kind(16)
        for p in policy.parameters():
            torch.nn.init.normal_(p, std=0.2)
        first = [policy(city, look(city, policy, r))[0][0, 0, :2] for r in (calm, busy)]
        assert first[0].allclose(first[1]) == (kind is not CommunicatingPolicy)


def test_the_observer_remembers_flows_then_forgets(city):
    counts = [reading(passages=torch.full((1, 6, 3), n, dtype=torch.int32)) for n in (0, 2, 3)]
    observer = Observer(city, 1, 4)
    x = [observer(r) for r in counts][-1]
    assert x.history.view(1, 5, 4, 3)[0, 0, :, 0].tolist() == [1, 2, 0, 0]  # latest first
    assert x.trend[0, 0] == pytest.approx(1.0) and observer.arrived[0, 0] == 3
    observer.reset(torch.tensor([0]))
    assert x.trend[0, 0] == pytest.approx(1.0) and (observer(counts[0]).history == 0).all()


def test_an_untrained_forecast_is_the_usual_flow(city):
    policy = PredictivePolicy(16)
    x = look(city, policy, reading(passages=torch.ones(1, 6, 3, dtype=torch.int32)))
    torch.testing.assert_close(policy(city, x)[1], usual(x.trend))


def test_actuated_rests_in_red_until_the_local_controller_wakes_up(city):
    resting = CityMap(city.lanes, city.walks, city.after, city.serves_lane, city.serves_walk,
                      torch.tensor([[True, True, True], [True, True, True]]), city.neighbours)  # fmt: skip
    everything = torch.ones(1, 2, 3, dtype=torch.bool)
    assert Actuated(rest=True).act(resting, reading(allowed=everything))[0, 0] == 2
    asleep = reading(allowed=everything, phase=torch.tensor([[2, 0]]), moving=torch.ones(1, 6))
    assert Actuated(rest=True).act(resting, asleep)[0, 0] == 2
    assert MaxPressure().act(resting, asleep)[0, 0] != 2
