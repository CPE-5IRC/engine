"""Runs a trained policy of any level."""

from __future__ import annotations

import torch
from torch import Tensor

from ..city import CityMap, Controller, Reading
from ..planner import PlanMap
from .communicating import CommunicatingPolicy
from .informed import InformedPolicy
from .local import LocalPolicy
from .observer import Observer
from .predictive import PredictivePolicy

LEVELS: dict[str, type[LocalPolicy]] = {
    "local": LocalPolicy,
    "predictive": PredictivePolicy,
    "communicating": CommunicatingPolicy,
    "informed": InformedPolicy,
}


class PolicyController(Controller):
    """Always takes the preferred phase of the policy. ``reset`` before another city."""

    def __init__(self, policy: LocalPolicy, streets: PlanMap | None = None) -> None:
        self.policy, self.streets = policy, streets
        self._observer: Observer | None = None

    @property
    def level(self) -> str:
        return next(name for name, kind in LEVELS.items() if type(self.policy) is kind)

    def reset(self) -> None:
        self._observer = None

    @torch.no_grad()
    def act(self, city: CityMap, reading: Reading) -> Tensor:
        if self._observer is None:
            self._observer = Observer(city, len(reading.phase), self.policy.memory, self.streets)
        logits, _ = self.policy(city, self._observer(reading))
        return logits.argmax(-1)

    @staticmethod
    def load(path: str, device: str = "cpu", streets: PlanMap | None = None) -> PolicyController:
        saved = torch.load(path, map_location=device, weights_only=True)
        policy = LEVELS[saved["level"]](saved["hidden"]).to(device)
        policy.load_state_dict(saved["weights"])
        return PolicyController(policy.eval(), streets)

    def save(self, path: str) -> None:
        torch.save({"level": self.level, "hidden": self.policy.hidden, "weights": self.policy.state_dict()}, path)
