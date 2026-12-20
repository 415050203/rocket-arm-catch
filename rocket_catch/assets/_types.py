"""Protocol for registered catch-arm system assets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pathlib import Path

    import mujoco

    from rocket_catch.dynamics.params import SystemParams


@runtime_checkable
class CatchSystemAssets(Protocol):
    """Protocol that every registered catch-arm system asset singleton satisfies."""

    name: str
    """Short identifier (e.g. ``'TRUSS_3D'``, ``'TRUSS_3D_RIGID'``, ``'STEEL_BEAM_S355'``)."""

    params: SystemParams
    """Single-source-of-truth physical parameter instance."""

    flexible: bool
    """Whether structural bending hinges are active."""

    mjcf_path: Path
    """Absolute path to the generated/saved MJCF XML file."""

    def build_xml(self) -> str:
        """Build and return the MuJoCo XML string for this system."""
        ...

    def load_model(self) -> mujoco.MjModel:
        """Compile and return a fresh ``mujoco.MjModel`` for this system."""
        ...
