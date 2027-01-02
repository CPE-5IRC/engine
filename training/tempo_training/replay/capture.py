import json


def capture(sink):
    from tempo_training.learning import sensors as g

    g.MODE = "loops"
    sim = g.sim
    bridge = g.training_bridge
    bridge.LocalView = g.ExtendedView

    class Recorder(bridge.Simulator):
        def reset(self, *args, **kw):
            frame = super().reset(*args, **kw)
            lanes = {}
            for lane in sim.lane.getIDList():
                allowed = sim.lane.getAllowed(lane)
                kind = (
                    (2 if "_c" in lane else 3)
                    if lane.startswith(":")
                    else int(bool(allowed) and "passenger" not in allowed)
                )
                if kind == 3 and allowed and "passenger" not in allowed:
                    continue
                lanes[lane] = [kind, sim.lane.getShape(lane)]
            lights = {}
            for node in self.topology:
                links = []
                for i, group in enumerate(sim.trafficlight.getControlledLinks(node)):
                    for lane, target, _ in group:
                        if lane in lanes and lanes[lane][0] == 0:
                            links.append([i, lane])
                        elif target in lanes:
                            links.append([i, target])
                lights[node] = [
                    sim.junction.getPosition(node),
                    links,
                    [bool(s.crossings) for s in frame.signals[node].services],
                ]
            self.data = {"lanes": lanes, "lights": lights, "frames": []}
            if sink:
                sink.start(self.data)
            return frame

        def step(self, frame, actions):
            cars = []
            for v in sim.vehicle.getIDList():
                x, y = sim.vehicle.getPosition(v)
                cars.append(
                    [
                        v,
                        round(x, 1),
                        round(y, 1),
                        round(sim.vehicle.getAngle(v)),
                        int(sim.vehicle.getSpeed(v) <= 5 / 3.6),
                    ]
                )
            people = []
            for p in sim.person.getIDList():
                x, y = sim.person.getPosition(p)
                people.append([p, round(x, 1), round(y, 1)])
            states = []
            for k in self.data["lights"]:
                obs = frame.signals[k]
                states.append(
                    [
                        sim.trafficlight.getRedYellowGreenState(k),
                        obs.mode,
                        obs.elapsed,
                        actions.get(k),
                        max(
                            [
                                obs.waiting[i]
                                for i, s in enumerate(obs.services)
                                if s.crossings
                            ]
                            + [0]
                        ),
                    ]
                )
            if sink:
                sink.add(frame.time_s, cars, people, states)
                nxt = super().step(frame, actions)
                if nxt.done:
                    sink.finish(nxt.time_s, states)
                return nxt

    bridge.Simulator = Recorder
    bridge.play(json.loads(input()))
