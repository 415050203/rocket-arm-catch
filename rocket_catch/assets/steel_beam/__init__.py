"""Teammate-aligned S355 solid steel beam benchmark asset singleton."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import mujoco

from rocket_catch.assets.mjcf_builder import build_efsm_beam_mjcf
from rocket_catch.dynamics.params import SolidSteelBeamParams, SystemParams

_MJCF_DIR = Path(__file__).resolve().parent / "mjcf"


@dataclass(frozen=True)
class SteelBeamAssets:
    """Registered asset singleton aligned with ``Rocket-Capture-Dynamics`` S355 beam."""

    name: str = "STEEL_BEAM_S355"
    params: SystemParams = field(default_factory=SolidSteelBeamParams)
    flexible: bool = True
    mjcf_path: Path = _MJCF_DIR / "efsm_s355_H_n6.xml"

    def build_xml(self, n_joints: int = 6, plane: Literal["H", "V"] = "H", damping_scale: float = 0.0) -> str:
        """Build the teammate-aligned eFSM MJCF XML string."""
        return build_efsm_beam_mjcf(self.params, n_joints=n_joints, plane=plane, damping_scale=damping_scale)

    def load_model(self, n_joints: int = 6, plane: Literal["H", "V"] = "H", damping_scale: float = 0.0) -> mujoco.MjModel:
        """Compile and return a fresh eFSM MuJoCo model."""
        return mujoco.MjModel.from_xml_string(self.build_xml(n_joints=n_joints, plane=plane, damping_scale=damping_scale))


STEEL_BEAM_ASSETS = SteelBeamAssets()
