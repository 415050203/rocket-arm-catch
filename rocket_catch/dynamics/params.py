"""Single source of truth for catch-arm and reusable-booster physical parameters.

Provides typed dataclass parameter containers explicitly supporting BOTH team parameter sets:

* :class:`TrussCatch3DParams` — Full 3D 6-DOF reusable booster (30 t, top catch pins)
  + dual 12 m hollow steel-truss flexible catch arms (internal ``t-m-s / kN`` units).
* :class:`SolidSteelBeamParams` — Exact physical alignment with the teammate benchmark
  repository ``Rocket-Capture-Dynamics`` (S355 solid rectangular steel beam:
  ``E=210 GPa, nu=0.30, rho=7850 kg/m^3, L=12 m, b=0.6 m, h=1.5 m, kappa=5/6``),
  available in both ``t-m-s`` and standard SI (``kg-m-s-N``) helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal


@dataclass(frozen=True)
class RocketParams:
    """3D 6-DOF rigid cylindrical reusable booster with top catch pins (lifting lugs)."""

    radius: float = 2.0
    """Booster cylindrical fuselage radius (m); 4.0 m diameter."""
    height: float = 26.0
    """Booster stage height (m)."""
    mass: float = 30.0
    """Landing dry mass including residual propellant (t)."""
    inertia_z: float = 120.0
    """Axial roll/yaw moment of inertia about CoM (t·m²)."""
    inertia_xy: float = 1600.0
    """Transverse pitch/roll moment of inertia about CoM (t·m²)."""
    com_below_pin: float = 10.8
    """Vertical offset of catch pins above CoM (m); tucked directly below grid fins (B12 style)."""
    hull_z_bottom: float = -12.0
    """Engine skirt bottom z-coordinate in booster body frame (m)."""
    hull_z_top: float = 14.0
    """Interstage top z-coordinate in booster body frame (m)."""
    pin_overhang: float = 0.64
    """Exact total radial protrusion of each B12 catch pin beyond hull radius R (m, including tip)."""
    pin_radius: float = 0.19
    """Stubby forged-steel cylindrical catch pin collision radius (m)."""
    nominal_x: float = 7.5
    """Nominal horizontal capture center x relative to tower hinges (m)."""
    nominal_y: float = 0.0
    """Nominal horizontal capture center y (m)."""
    init_pin_clearance_z: float = 1.10
    """Default initial pin bottom clearance above catch-arm top rail (m)."""
    nominal_descent_vz: float = -1.20
    """Nominal controlled hover-descent vertical speed (m/s)."""


@dataclass(frozen=True)
class CatchArmParams:
    """Single 3D flexible catch-arm beam parameters (t-m-s / kN unit system)."""

    length: float = 12.0
    """Arm length L (m)."""
    mass: float = 12.0
    """Single-arm total structural mass (t)."""
    half_width: float = 0.30
    """Horizontal half-width b/2 in Y (m) -> full width b = 0.60 m."""
    half_height: float = 0.75
    """Vertical half-depth h/2 in Z (m) -> full depth h = 1.50 m."""
    EI: float = 6.0e5
    """Horizontal flexural rigidity EI_z (kN·m²); gives f1_h ≈ 3.010 Hz."""
    EI_vert: float = 1.2e6
    """Vertical flexural rigidity EI_y (kN·m²); gives f1_v ≈ 4.257 Hz."""
    EA: float = 5.0e6
    """Axial rigidity EA (kN)."""
    ksGA: float = 1.0e6
    """Timoshenko shear rigidity kappa*G*A (kN)."""
    damping_ratio: float = 0.02
    """First-mode structural damping ratio zeta_1 (2% steel truss)."""
    n_segments: int = 6
    """Number of rigid segments (trapezoidal FSM) or compliant joints (eFSM)."""
    root_half_spacing: float = 3.0
    """Half-spacing between top (+Y) and bottom (-Y) tower root hinges (m)."""
    torque_limit: float = 6000.0
    """Root hydraulic slewing actuator torque saturation (kN·m)."""
    open_angle_deg: float = 16.0
    """Initial wide-open waiting angle (+/- symmetric, deg)."""
    fsm_formulation: Literal["trapezoidal", "efsm"] = "trapezoidal"
    """FSM discretization: ``trapezoidal`` (3D catch default) or ``efsm`` (Rocket-Capture-Dynamics)."""

    @property
    def linear_mass(self) -> float:
        """Mass per unit length rho*A (t/m)."""
        return self.mass / self.length

    @property
    def first_cantilever_freq_hz(self) -> float:
        """Analytical Euler-Bernoulli 1st horizontal cantilever frequency (Hz)."""
        beta1_L = 1.8751040687
        omega1 = (beta1_L ** 2 / self.length ** 2) * math.sqrt(self.EI / self.linear_mass)
        return omega1 / (2.0 * math.pi)

    @property
    def first_vertical_freq_hz(self) -> float:
        """Analytical Euler-Bernoulli 1st vertical cantilever frequency (Hz)."""
        beta1_L = 1.8751040687
        omega1 = (beta1_L ** 2 / self.length ** 2) * math.sqrt(self.EI_vert / self.linear_mass)
        return omega1 / (2.0 * math.pi)

    def nominal_close_angle_rad_for(self, rocket: RocketParams) -> float:
        """Nominal top-arm root angle (rad) tangent to ``rocket`` at nominal position."""
        dx = rocket.nominal_x
        dy = -self.root_half_spacing
        dist = math.hypot(dx, dy)
        r_eff = rocket.radius + self.half_width
        alpha = math.atan2(dy, dx)
        return alpha + math.asin(r_eff / dist)

    def nominal_contact_arc_length_for(self, rocket: RocketParams) -> float:
        """Arc-length station s_c (m) from root hinge to nominal tangent contact."""
        dx = rocket.nominal_x
        dy = -self.root_half_spacing
        dist = math.hypot(dx, dy)
        r_eff = rocket.radius + self.half_width
        return math.sqrt(max(dist ** 2 - r_eff ** 2, 0.0))

    @property
    def nominal_close_angle_rad(self) -> float:
        """Nominal top-arm root angle (rad) using default :class:`RocketParams`."""
        return self.nominal_close_angle_rad_for(RocketParams())

    @property
    def nominal_contact_arc_length(self) -> float:
        """Nominal tangent contact station s_c (m) using default :class:`RocketParams`."""
        return self.nominal_contact_arc_length_for(RocketParams())


@dataclass(frozen=True)
class ContactSafetyParams:
    """3D contact mechanics, gravity, and structural safety constraints (t-m-s / kN)."""

    gravity_z: float = -9.81
    """Gravitational acceleration along Z (m/s²)."""
    stiffness_kN_per_m: float = 5.0e3
    """Reference cushion rail secant stiffness K_c (kN/m = 5.0e6 N/m)."""
    restitution: float = 0.35
    """Local cushion effective coefficient of restitution."""
    hertz_exponent: float = 1.5
    """Hunt-Crossley / Hertz normal contact exponent."""
    friction_mu: float = 0.30
    """3D Coulomb sliding friction coefficient on catch rails."""
    allowable_contact_force: float = 600.0
    """Allowable peak contact force per arm (kN, ~2g lateral/vertical limit)."""
    yield_root_moment: float = 8000.0
    """Allowable structural bending moment limit (kN·m)."""
    sim_dt: float = 0.002
    """Physics integration timestep (s, 500 Hz)."""
    ctrl_dt: float = 0.02
    """Control update timestep (s, 50 Hz = 10 physics substeps)."""
    # Calibrated Week 2 MuJoCo contact parameters (single-point Hunt-Crossley fit)
    mujoco_solref: tuple[float, float] = (-407.89, -17.63)
    """Single-point negative solref (-k_spec, -b_spec) calibrated to Hunt-Crossley."""
    mujoco_solimp: tuple[float, float, float, float, float] = (0.0721, 0.4554, 0.1026, 0.50, 2.0)
    """Progressive impedance solimp (d0, dwidth, width, midpoint, power)."""
    hull_multipoint_scale: float = 3.5
    """Divisor applied to hull cylinder-box solref to account for ~4 parallel contacts."""
    pin_multipoint_scale: float = 2.0
    """Divisor applied to pin capsule-box solref to account for 2 parallel contacts."""


@dataclass(frozen=True)
class ErrorEnvelopeParams:
    """Initial 3D rocket state dispersion ranges for sensitivity & Monte Carlo studies."""

    pos_x_range: tuple[float, float] = (-0.8, 0.8)
    pos_y_range: tuple[float, float] = (-0.8, 0.8)
    vel_x_range: tuple[float, float] = (-1.2, 1.2)
    vel_y_range: tuple[float, float] = (-1.2, 1.2)
    vel_z_range: tuple[float, float] = (-2.0, -0.6)
    tilt_deg_range: tuple[float, float] = (-4.0, 4.0)
    yaw_deg_range: tuple[float, float] = (-8.0, 8.0)
    omega_xy_range: tuple[float, float] = (-0.070, 0.070)
    omega_z_range: tuple[float, float] = (-0.0873, 0.0873)


@dataclass(frozen=True)
class RocketActuatorParams:
    """6-DOF main-engine TVC + RCS actuator envelope (adapted from Stage-B 6-DOF model).

    Internal units: ``t - m - s / kN / kN·m``. Engine nozzle sits at ``-11.5 m`` along
    booster body ``-z_B`` so gimbal deflection produces authentic ``r_T x T_B`` torque.
    """

    min_thrust_kN: float = 120.0
    """Minimum throttled main-engine thrust (kN, ~0.41 mg)."""
    max_thrust_kN: float = 540.0
    """Maximum main-engine landing thrust (kN, ~1.83 mg)."""
    engine_pos_b_m: tuple[float, float, float] = (0.0, 0.0, -11.5)
    """Engine gimbal pivot position in booster body frame relative to CoM (m)."""
    max_gimbal_rad: float = math.radians(8.0)
    """Circular 2D TVC gimbal cone limit (rad, 8 deg)."""
    max_rcs_torque_kNm: tuple[float, float, float] = (550.0, 550.0, 180.0)
    """Body-frame 3-axis RCS / hot-gas thruster torque limits ``(Mx, My, Mz)`` (kN·m)."""
    gimbal_tau_s: float = 0.04
    """First-order hydraulic TVC servo time constant (s)."""
    throttle_tau_s: float = 0.05
    """First-order main-engine throttle lag time constant (s)."""
    cutoff_pin_force_kN: float = 60.0
    """Total pin contact normal force triggering landing engine cutoff (kN)."""
    cutoff_ramp_s: float = 0.08
    """Smooth thrust tail-off duration after pin touchdown trigger (s)."""
    rcs_post_cutoff_s: float = 0.25
    """RCS smooth fade-out duration after touchdown so steady suspension is arm-only (s)."""


@dataclass(frozen=True)
class ApproachEnvelopeParams:
    """High-altitude large-dispersion 3D approach window for coupled rocket+arm capture."""

    pin_clearance_range: tuple[float, float] = (6.0, 10.0)
    pos_x_range: tuple[float, float] = (-2.0, 2.0)
    pos_y_range: tuple[float, float] = (-2.0, 2.0)
    vel_x_range: tuple[float, float] = (-2.0, 2.0)
    vel_y_range: tuple[float, float] = (-2.0, 2.0)
    vel_z_range: tuple[float, float] = (-3.5, -1.5)
    tilt_deg_range: tuple[float, float] = (-8.0, 8.0)
    yaw_deg_range: tuple[float, float] = (-15.0, 15.0)
    omega_xy_range: tuple[float, float] = (-0.10, 0.10)
    omega_z_range: tuple[float, float] = (-0.12, 0.12)


@dataclass(frozen=True)
class SystemParams:
    """Base aggregate parameter container for catch-arm and booster systems."""

    name: str = "BASE"
    unit_system: Literal["t-m-s", "kg-m-s"] = "t-m-s"
    rocket: RocketParams = field(default_factory=RocketParams)
    rocket_actuator: RocketActuatorParams = field(default_factory=RocketActuatorParams)
    arm: CatchArmParams = field(default_factory=CatchArmParams)
    contact: ContactSafetyParams = field(default_factory=ContactSafetyParams)
    error_envelope: ErrorEnvelopeParams = field(default_factory=ErrorEnvelopeParams)
    approach_envelope: ApproachEnvelopeParams = field(default_factory=ApproachEnvelopeParams)
    # Calibrated FSM multipliers (Week 2 QEM + f1/zeta1 calibration)
    fsm_stiffness_scale: float = 1.00530
    fsm_damping_beta_horiz: float = 0.002103
    fsm_damping_beta_vert: float = 0.002103 * (
        CatchArmParams().first_cantilever_freq_hz / CatchArmParams().first_vertical_freq_hz
    )
    root_hub_mass: float = 1.0
    root_hub_inertia_z: float = 30.0
    root_drive_damping: float = 20.0
    # Default Level-1 PD gains (kN·m/rad, kN·m·s/rad)
    pd_kp: float = 1.5e4
    pd_kd: float = 3.5e3


@dataclass(frozen=True)
class TrussCatch3DParams(SystemParams):
    """Primary 3D 6-DOF rocket + dual flexible steel-truss catch-arm system."""

    name: str = "TRUSS_3D"


@dataclass(frozen=True)
class SolidSteelBeamParams(SystemParams):
    """Teammate-aligned solid S355 steel beam benchmark (``Rocket-Capture-Dynamics``).

    Exact physical inputs from ``Rocket-Capture-Dynamics/建模方法对比/05_程序与模型/统一钢梁与阻尼参数.json``:
        * E = 210 GPa, nu = 0.30, rho = 7850 kg/m³, kappa = 5/6
        * L = 12.0 m, b = 0.6 m (Y), h = 1.5 m (Z), A = 0.9 m², mass = 84.78 t
        * Iz = 0.027 m⁴ (horizontal bending, EI_h = 5.67e6 kN·m²)
        * Iy = 0.16875 m⁴ (vertical bending, EI_v = 3.54375e7 kN·m²)
        * EA = 1.89e8 kN, kappa*G*A = 6.0576923e7 kN
        * Nominal modal damping ratio zeta = 0.0005 (loss factor eta = 0.001)
    """

    name: str = "STEEL_BEAM_S355"
    E_GPa: float = 210.0
    nu: float = 0.30
    rho_kg_m3: float = 7850.0
    kappa: float = 5.0 / 6.0
    arm: CatchArmParams = field(
        default_factory=lambda: CatchArmParams(
            length=12.0,
            mass=7850.0 * 0.6 * 1.5 * 12.0 / 1000.0,  # 84.78 t
            half_width=0.30,
            half_height=0.75,
            # Convert N·m² -> kN·m² (/ 1e3) for internal t-m-s consistency
            EI=210e9 * (1.5 * 0.6 ** 3 / 12.0) / 1e3,        # 5.670e6 kN·m²
            EI_vert=210e9 * (0.6 * 1.5 ** 3 / 12.0) / 1e3,   # 3.54375e7 kN·m²
            EA=210e9 * (0.6 * 1.5) / 1e3,                    # 1.890e8 kN
            ksGA=(5.0 / 6.0) * (210e9 / (2.0 * 1.3)) * (0.6 * 1.5) / 1e3,  # 6.0576923e7 kN
            damping_ratio=0.0005,
            n_segments=6,
            fsm_formulation="efsm",
        )
    )
    contact: ContactSafetyParams = field(
        default_factory=lambda: ContactSafetyParams(
            gravity_z=0.0,
            sim_dt=0.0001,
        )
    )
    fsm_stiffness_scale: float = 1.0

    @property
    def area_m2(self) -> float:
        return (2.0 * self.arm.half_width) * (2.0 * self.arm.half_height)

    @property
    def Iz_m4(self) -> float:
        """Second moment of area for horizontal (Y) bending about Z axis (m⁴)."""
        b = 2.0 * self.arm.half_width
        h = 2.0 * self.arm.half_height
        return h * (b ** 3) / 12.0

    @property
    def Iy_m4(self) -> float:
        """Second moment of area for vertical (Z) bending about Y axis (m⁴)."""
        b = 2.0 * self.arm.half_width
        h = 2.0 * self.arm.half_height
        return b * (h ** 3) / 12.0


# Default singletons for convenient importing
DEFAULT_TRUSS_PARAMS = TrussCatch3DParams()
DEFAULT_STEEL_BEAM_PARAMS = SolidSteelBeamParams()
