"""Independent bridge process for the three equal-budget GAT experiments."""

import json
import sys
from dataclasses import dataclass, replace

from tempo_training.paths import SIM

sys.path.insert(0, str(SIM))

from bridge import training_bridge
from tempo_simulator.agent_observation import Lane
from tempo_simulator.simulator import sim


@dataclass(frozen=True, slots=True)
class InstrumentedLane(Lane):
    extra: tuple


class ExtendedView(training_bridge.LocalView):
    def __init__(self, junction, **opts):
        super().__init__(junction, **opts)
        self.names = list(dict.fromkeys(l for s in junction.services for l in s.lanes))
        self.links = {}
        self.length = {}
        if MODE == "loops":
            return
        for lane in self.names:
            links = {}
            for link in sim.lane.getLinks(lane):
                dest = link[0]
                edge = sim.lane.getEdgeID(dest)
                if edge in self.outgoing:
                    links.setdefault(edge, set()).add(dest)
                    self.length[dest] = sim.lane.getLength(dest)
            self.links[lane] = {e: sorted(ls) for e, ls in links.items()}
            assert links

    def features(self, name):
        if MODE == "loops":
            return (0.0,) * 6
        cars = sim.lane.getLastStepVehicleIDs(name)
        queued = sum(sim.vehicle.getSpeed(v) <= 5 / 3.6 for v in cars)
        by_exit = {}
        for edge, lanes in self.links[name].items():
            by_exit[edge] = sum(
                min(1.0, 6 * sim.lane.getLastStepVehicleNumber(l) / self.length[l])
                for l in lanes
            ) / len(lanes)
        loads = list(by_exit.values())
        observed = (queued / 10, sum(loads) / len(loads), max(loads))
        if MODE == "queue":
            return (*observed, 0.0, 0.0, 0.0)
        intents = []
        for v in cars:
            route = sim.vehicle.getRoute(v)
            idx = sim.vehicle.getRouteIndex(v) + 1
            if idx < len(route) and route[idx] in by_exit:
                intents.append(by_exit[route[idx]])
        return (
            *observed,
            sum(intents) / max(1, len(intents)),
            intents[-1] if intents else 0.0,
            sum(v >= 0.8 for v in intents) / 10,
        )

    def update(self, obs, slots=()):
        local = super().update(obs, slots)
        if obs.legal == (-1,):
            return local
        lanes = []
        for name, l in zip(self.names, local.lanes, strict=True):
            assert (l.incoming, l.outgoing) == self.lanes[name]
            lanes.append(
                InstrumentedLane(
                    l.service,
                    l.incoming,
                    l.outgoing,
                    l.upstream_present,
                    l.stop_present,
                    l.estimated_vehicles,
                    l.entries_10s,
                    l.exits_10s,
                    l.presence_10s,
                    self.features(name),
                )
            )
        return replace(local, lanes=tuple(lanes))


if __name__ == "__main__":
    MODE = sys.argv[1]
    assert MODE in ("loops", "queue", "intent")
    training_bridge.LocalView = ExtendedView
    for line in sys.stdin:
        training_bridge.play(json.loads(line))
