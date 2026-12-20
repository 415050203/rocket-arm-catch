"""Multi-system asset registry for rocket catch-arm models."""

from __future__ import annotations

from rocket_catch.assets._registry import _SYSTEMS
from rocket_catch.assets._types import CatchSystemAssets
from rocket_catch.assets.steel_beam import STEEL_BEAM_ASSETS
from rocket_catch.assets.truss_3d import TRUSS_3D_ASSETS, TRUSS_3D_RIGID_ASSETS


def get_system(name: str) -> CatchSystemAssets:
    """Return the registered :class:`CatchSystemAssets` singleton for ``name``."""
    key = name.upper()
    if key not in _SYSTEMS:
        available = ", ".join(sorted(_SYSTEMS))
        raise KeyError(f"Unknown catch system '{name}'. Available: {available}")
    return _SYSTEMS[key]


def list_systems() -> list[str]:
    """Return sorted list of registered catch-system identifiers."""
    return sorted(_SYSTEMS)


__all__ = [
    "CatchSystemAssets",
    "STEEL_BEAM_ASSETS",
    "TRUSS_3D_ASSETS",
    "TRUSS_3D_RIGID_ASSETS",
    "get_system",
    "list_systems",
]
