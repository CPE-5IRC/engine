"""Learned controllers, in four levels that share the same inputs, outputs and training.

1. ``local``: a junction sees its own sensors, now.
2. ``predictive``: it also remembers the last minutes, and forecasts who will arrive.
3. ``communicating``: neighbouring junctions also exchange messages.
4. ``informed``: they also know their streets, their usual traffic and the plan of the city.

Each level only adds one ability to the previous one, so their results can be compared.

``guided`` is another way to learn: the policy does not start from nothing, it corrects the planner.
``relay`` lets the learned policy decide while traffic flows, and the planner once it gets dense.
"""

from .communicating import CommunicatingPolicy
from .controller import LEVELS, PolicyController
from .guided import GuidedPlanner, GuidedPolicy
from .informed import InformedPolicy
from .local import LocalPolicy
from .observer import Features, Observer
from .predictive import PredictivePolicy
from .relay import Relay

__all__ = [
    "LEVELS",
    "CommunicatingPolicy",
    "Features",
    "GuidedPlanner",
    "GuidedPolicy",
    "InformedPolicy",
    "LocalPolicy",
    "Observer",
    "PolicyController",
    "PredictivePolicy",
    "Relay",
]
