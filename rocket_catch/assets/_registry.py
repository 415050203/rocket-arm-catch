"""Internal system registry mapping names to ``CatchSystemAssets`` singletons."""

from __future__ import annotations

from rocket_catch.assets._types import CatchSystemAssets
from rocket_catch.assets.steel_beam import STEEL_BEAM_ASSETS
from rocket_catch.assets.truss_3d import TRUSS_3D_ASSETS, TRUSS_3D_RIGID_ASSETS

_SYSTEMS: dict[str, CatchSystemAssets] = {
    "TRUSS_3D": TRUSS_3D_ASSETS,
    "TRUSS_3D_RIGID": TRUSS_3D_RIGID_ASSETS,
    "STEEL_BEAM_S355": STEEL_BEAM_ASSETS,
}
