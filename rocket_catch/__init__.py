"""Rocket-Catch: 3D 6-DOF reusable-rocket flexible catch-arm simulation framework.

Provides a modular package layout for 3D catch dynamics and control while maintaining
full physical & benchmark alignment with Rocket-Capture-Dynamics:
    - ``rocket_catch.dynamics``: Single-source parameter dataclasses, QEM, FSM/eFSM,
      analytical Hunt-Crossley contact, and hover-descent thrust models.
    - ``rocket_catch.assets``: Typed asset protocol, registry (``get_system``), and
      parametric MJCF builders.
    - ``rocket_catch.trajectories``: Time-parameterized arm-closure references.
    - ``rocket_catch.controllers``: Dict-based controllers (PD, Admittance/Impedance),
      structured logger, and CLI runner.
    - ``rocket_catch.runner``: Headless MuJoCo rollout and 3D multi-view rendering.
    - ``rocket_catch.tasks``: RL environment namespace (Week 3).
"""

from __future__ import annotations

__version__ = "0.2.0"
