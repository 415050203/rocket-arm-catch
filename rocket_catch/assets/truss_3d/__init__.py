"""3D 6-DOF tapered-truss catch-arm asset singletons (flexible & rigid)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco

from rocket_catch.assets.mjcf_builder import build_capture_3d_mjcf
from rocket_catch.dynamics.params import SystemParams, TrussCatch3DParams

_MJCF_DIR = Path(__file__).resolve().parent / "mjcf"


@dataclass(frozen=True)
class Truss3DAssets:
    """Registered asset singleton for the full 3D 6-DOF truss catch system."""

    name: str = "TRUSS_3D"
    params: SystemParams = field(default_factory=TrussCatch3DParams)
    flexible: bool = True
    mjcf_path: Path = _MJCF_DIR / "rocket_dual_arm_catch_3d.xml"

    def build_xml(self) -> str:
        """Build the 3D 6-DOF MJCF XML string from ``self.params``."""
        return build_capture_3d_mjcf(self.params, flexible=self.flexible)

    def save_xml(self) -> Path:
        """Write the generated XML to ``self.mjcf_path``."""
        self.mjcf_path.parent.mkdir(parents=True, exist_ok=True)
        self.mjcf_path.write_text(self.build_xml(), encoding="utf-8")
        return self.mjcf_path

    def load_model(self) -> mujoco.MjModel:
        """Compile and return a fresh MuJoCo model."""
        return mujoco.MjModel.from_xml_string(self.build_xml())


TRUSS_3D_ASSETS = Truss3DAssets(
    name="TRUSS_3D",
    params=TrussCatch3DParams(),
    flexible=True,
    mjcf_path=_MJCF_DIR / "rocket_dual_arm_catch_3d.xml",
)

TRUSS_3D_RIGID_ASSETS = Truss3DAssets(
    name="TRUSS_3D_RIGID",
    params=TrussCatch3DParams(name="TRUSS_3D_RIGID"),
    flexible=False,
    mjcf_path=_MJCF_DIR / "rocket_dual_arm_catch_3d_rigid.xml",
)
