"""Controller package for Rocket-Catch."""

from __future__ import annotations

from typing import Any

from rocket_catch.controllers.base import CatchState, CatchTarget, ControllerBase
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.pd import RootPDController
from rocket_catch.controllers.rocket_guidance import RocketCascadeCfg, RocketCascadeController
from rocket_catch.controllers.utils import Logger

__all__ = [
    "AdmittanceImpedanceController",
    "CatchState",
    "CatchTarget",
    "ControllerBase",
    "CoupledCatchController",
    "Logger",
    "RLVariableImpedanceController",
    "RocketCascadeCfg",
    "RocketCascadeController",
    "RootPDController",
]


def __getattr__(name: str) -> Any:
    if name == "RLVariableImpedanceController":
        from rocket_catch.controllers.rl_vic import RLVariableImpedanceController

        return RLVariableImpedanceController
    if name == "CoupledCatchController":
        from rocket_catch.controllers.coupled import CoupledCatchController

        return CoupledCatchController
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
