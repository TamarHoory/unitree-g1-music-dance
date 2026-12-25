"""Standalone MuJoCo upper-body control simulation for Unitree G1 EDU (29-DOF).

Loads ``~/unitree_mujoco/unitree_robots/g1/scene.xml``, replaces all 29 motor
actuators with torque-limited position actuators using the PD gains from
``g1_control.py``, stabilizes free standing with ``ActiveBalanceController``
(no band required!), and executes a smooth upper-body motion routine before
holding ``Q_STAND``.

Viewer keyboard controls:
    6 : Toggle active balance controller ON / OFF
    7 : Lift / strengthen optional virtual elastic band
    8 : Lower / weaken optional virtual elastic band
    9 : Attach / release optional virtual elastic band (starts RELEASED)
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np

from g1_control import (
    ACTUATOR_NAMES,
    JOINT_NAMES,
    KD,
    KP,
    NUM_JOINTS,
    Q_STAND,
    STAND_PELVIS_HEIGHT,
    TORQUE_LIMITS,
    ActiveBalanceController,
    PoseBlender,
    make_pose,
    return_to_stand,
)

# ---------------------------------------------------------------------------
# Paths & timing constants
# ---------------------------------------------------------------------------

DEFAULT_SCENE_XML: Path = (
    Path.home() / "unitree_mujoco" / "unitree_robots" / "g1" / "scene.xml"
)

SIM_MAX_TIMESTEP: float = 0.002   # 500 Hz physics (stable with Kp up to 550)
RENDER_HZ: float = 25.0           # 25 Hz viewer sync (smooth & responsive in VirtualBox)
INITIAL_STAND_HOLD: float = 2.0   # Settle CoM cleanly onto foot center before moving
MOVE_DURATION: float = 2.5        # Each routine transition (~2.5 s)
HOLD_DURATION: float = 0.8        # Short hold between moves

# GLFW keycodes for top-row and numpad 6 / 7 / 8 / 9
KEY_BALANCE_TOGGLE = (ord("6"), 326)
KEY_BAND_UP = (ord("7"), 327)
KEY_BAND_DOWN = (ord("8"), 328)
KEY_BAND_TOGGLE = (ord("9"), 329)


# ---------------------------------------------------------------------------
# Model loading & position actuator conversion
# ---------------------------------------------------------------------------

def _set_spec_limited(actuator: object, attr: str, enabled: bool) -> None:
    """Set ctrllimited/forcelimited compatibly across MuJoCo 3.2 and 3.3+."""
    if hasattr(mujoco, "mjtLimited"):
        enum_val = (
            mujoco.mjtLimited.mjLIMITED_TRUE
            if enabled
            else mujoco.mjtLimited.mjLIMITED_FALSE
        )
        try:
            setattr(actuator, attr, enum_val)
            return
        except TypeError:
            pass
    setattr(actuator, attr, bool(enabled))


def _is_valid_range(bounds: np.ndarray) -> bool:
    """Return True if a 2-element [lo, hi] range is finite and strictly ordered."""
    return (
        len(bounds) == 2
        and np.all(np.isfinite(bounds))
        and float(bounds[0]) < float(bounds[1])
    )


def load_model_with_position_actuators(scene_xml: Path) -> mujoco.MjModel:
    """Load the G1 scene and replace its 29 actuators with PD position actuators.

    Uses ``mujoco.MjSpec`` on MuJoCo 3.2+ (the recommended procedural editing
    path) and falls back to in-place compiled ``MjModel`` actuator conversion
    on older MuJoCo 3.x releases.
    """
    scene_path = Path(scene_xml).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(
            f"G1 scene XML not found at: {scene_path}\n"
            "Verify that ~/unitree_mujoco/unitree_robots/g1/scene.xml exists."
        )

    if hasattr(mujoco, "MjSpec") and hasattr(mujoco.MjSpec, "from_file"):
        spec = mujoco.MjSpec.from_file(str(scene_path))
        if hasattr(spec, "delete") and hasattr(spec, "joint"):
            return _load_via_mjspec(spec, scene_path)
    return _load_via_mjmodel_fallback(scene_path)


def _load_via_mjspec(spec: mujoco.MjSpec, scene_path: Path) -> mujoco.MjModel:
    """Replace actuators in MjSpec with position servos and compile."""

    # Velocity-implicit integration is essential for high Kd stability
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if spec.option.timestep <= 0.0 or spec.option.timestep > SIM_MAX_TIMESTEP:
        spec.option.timestep = SIM_MAX_TIMESTEP

    # Capture original motor torque limits before deleting existing actuators
    original_torque_ranges: Dict[str, Tuple[float, float]] = {}
    existing_actuators = list(spec.actuators)
    for act in existing_actuators:
        target_joint = str(act.target)
        fr = np.asarray(act.forcerange, dtype=np.float64)
        cr = np.asarray(act.ctrlrange, dtype=np.float64)
        if _is_valid_range(fr):
            original_torque_ranges[target_joint] = (float(fr[0]), float(fr[1]))
        elif _is_valid_range(cr):
            original_torque_ranges[target_joint] = (float(cr[0]), float(cr[1]))

    for act in existing_actuators:
        spec.delete(act)

    # Validate every expected joint exists and add a matching position actuator
    for i, (joint_name, act_name) in enumerate(zip(JOINT_NAMES, ACTUATOR_NAMES)):
        joint_spec = spec.joint(joint_name)
        if joint_spec is None:
            raise ValueError(
                f"Expected joint '{joint_name}' not found in {scene_path}"
            )

        kp = float(KP[i])
        kd = float(KD[i])

        servo = spec.add_actuator(
            name=act_name,
            target=joint_name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )

        # MuJoCo 3.3.3+ provides set_to_position; 3.2.0-3.3.2 sets gain/bias directly
        if hasattr(servo, "set_to_position"):
            servo.set_to_position(kp=kp, kv=kd)
        else:
            servo.dyntype = mujoco.mjtDyn.mjDYN_NONE
            servo.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            servo.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            servo.gainprm[:] = 0.0
            servo.gainprm[0] = kp
            servo.biasprm[:] = 0.0
            servo.biasprm[1] = -kp
            servo.biasprm[2] = -kd

        # Preserve torque limits as forcerange so the position servo stays realistic
        if joint_name in original_torque_ranges:
            t_lo, t_hi = original_torque_ranges[joint_name]
        else:
            t_lim = float(TORQUE_LIMITS[i])
            t_lo, t_hi = -t_lim, t_lim
        _set_spec_limited(servo, "forcelimited", True)
        servo.forcerange = [t_lo, t_hi]

        # Match position target limits to the joint's physical range
        j_range = np.asarray(joint_spec.range, dtype=np.float64)
        if _is_valid_range(j_range):
            _set_spec_limited(servo, "ctrllimited", True)
            servo.ctrlrange = [float(j_range[0]), float(j_range[1])]
        else:
            _set_spec_limited(servo, "ctrllimited", False)

    model = spec.compile()
    _verify_compiled_model(model)
    _optimize_viewer_rendering(model)
    return model


def _load_via_mjmodel_fallback(scene_path: Path) -> mujoco.MjModel:
    """Fallback for MuJoCo < 3.2: convert compiled motor actuators in-place."""
    model = mujoco.MjModel.from_xml_path(str(scene_path))

    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if model.opt.timestep <= 0.0 or model.opt.timestep > SIM_MAX_TIMESTEP:
        model.opt.timestep = SIM_MAX_TIMESTEP

    for i, (joint_name, act_name) in enumerate(zip(JOINT_NAMES, ACTUATOR_NAMES)):
        jnt_view = model.joint(joint_name)
        act_view = model.actuator(act_name)
        act_id = act_view.id
        jnt_id = jnt_view.id

        # Extract torque range from existing motor before overwriting ctrlrange
        orig_fr = model.actuator_forcerange[act_id].copy()
        orig_cr = model.actuator_ctrlrange[act_id].copy()
        if _is_valid_range(orig_fr):
            t_lo, t_hi = float(orig_fr[0]), float(orig_fr[1])
        elif _is_valid_range(orig_cr):
            t_lo, t_hi = float(orig_cr[0]), float(orig_cr[1])
        else:
            t_lim = float(TORQUE_LIMITS[i])
            t_lo, t_hi = -t_lim, t_lim

        kp = float(KP[i])
        kd = float(KD[i])

        model.actuator_dyntype[act_id] = mujoco.mjtDyn.mjDYN_NONE
        model.actuator_gaintype[act_id] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[act_id] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[act_id, :] = 0.0
        model.actuator_gainprm[act_id, 0] = kp
        model.actuator_biasprm[act_id, :] = 0.0
        model.actuator_biasprm[act_id, 1] = -kp
        model.actuator_biasprm[act_id, 2] = -kd

        model.actuator_forcelimited[act_id] = 1
        model.actuator_forcerange[act_id] = [t_lo, t_hi]

        if model.jnt_limited[jnt_id]:
            model.actuator_ctrllimited[act_id] = 1
            model.actuator_ctrlrange[act_id] = model.jnt_range[jnt_id].copy()
        else:
            model.actuator_ctrllimited[act_id] = 0

    _verify_compiled_model(model)
    _optimize_viewer_rendering(model)
    return model


def _optimize_viewer_rendering(model: mujoco.MjModel) -> None:
    """Disable shadow maps and floor reflections for smooth VirtualBox OpenGL."""
    if model.nlight > 0:
        model.light_castshadow[:] = 0
    if model.nmat > 0:
        model.mat_reflectance[:] = 0.0


def _verify_compiled_model(model: mujoco.MjModel) -> None:
    """Confirm expected body, joint, and actuator counts on the compiled model."""
    _ = model.body("pelvis")
    if model.nu != NUM_JOINTS:
        raise ValueError(
            f"Expected {NUM_JOINTS} actuators after conversion, got {model.nu}"
        )
    for joint_name, act_name in zip(JOINT_NAMES, ACTUATOR_NAMES):
        _ = model.joint(joint_name)
        _ = model.actuator(act_name)


# ---------------------------------------------------------------------------
# Virtual elastic band on the pelvis
# ---------------------------------------------------------------------------

class VirtualElasticBand:
    """Overhead virtual elastic band / harness supporting the G1 pelvis.

    Physics tuning rationale (robot total mass ~35.1 kg, weight ~344 N):
    - Vertical tension-only spring: at standing height (~0.781 m) with default
      ``z_anchor = z_stand + 0.065 m`` and ``k_z = 2000 N/m``, the band carries
      ~130 N (~38% of body weight). That leaves ~214 N pressing the feet firmly
      onto the floor (no floating / no launching), while ramping smoothly to
      100% of body weight within ~11 cm of sag so the robot cannot collapse.
    - Gentle overhead gantry horizontal centering + two-strap roll/pitch
      uprighting torque keeps the upper body upright during arm raises and
      waist twists without locking the legs or lifting the feet.
    - Releasing the band (key 9) zeros all external wrenches immediately;
      reattaching ramps tension smoothly over 0.25 s to avoid sudden jerks.
    """

    DEFAULT_Z_OFFSET: float = 0.065   # m above standing pelvis height (~38% weight)
    DEFAULT_KZ: float = 2000.0        # N/m vertical stiffness
    DEFAULT_CZ: float = 350.0         # N*s/m vertical damping (zeta ~ 0.66)

    DEFAULT_KXY: float = 400.0        # N/m gentle horizontal tether
    DEFAULT_CXY: float = 90.0         # N*s/m horizontal damping

    DEFAULT_KRP: float = 250.0        # N*m/rad roll/pitch uprighting (> m*g*h ~ 86)
    DEFAULT_CRP: float = 25.0         # N*m*s/rad roll/pitch damping

    DEFAULT_KYAW: float = 40.0        # N*m/rad gentle pelvis yaw hold
    DEFAULT_CYAW: float = 8.0         # N*m*s/rad pelvis yaw damping

    Z_STEP: float = 0.02              # m per keypress (7 / 8)
    KZ_STEP: float = 250.0            # N/m per keypress (7 / 8)
    REATTACH_RAMP_S: float = 0.25     # Smooth tension ramp on reattach

    def __init__(
        self,
        model: mujoco.MjModel,
        stand_z: float,
        attached: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self.pelvis_id: int = int(model.body("pelvis").id)
        self.total_mass: float = float(np.sum(model.body_mass))
        self.weight: float = self.total_mass * abs(float(model.opt.gravity[2]))

        self.stand_z: float = float(stand_z)
        self.anchor_xy: np.ndarray = np.array([0.0, 0.0], dtype=np.float64)
        self.z_anchor: float = self.stand_z + self.DEFAULT_Z_OFFSET
        self.k_z: float = self.DEFAULT_KZ
        self.c_z: float = self.DEFAULT_CZ

        self.attached: bool = bool(attached)
        self._ramp: float = 1.0 if self.attached else 0.0
        self._last_fz: float = 0.0
        self._vel6: np.ndarray = np.zeros(6, dtype=np.float64)
        self._world_up: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def strengthen(self) -> str:
        """Key 7: lift anchor and stiffen the elastic band (reattaches if released)."""
        with self._lock:
            was_detached = not self.attached
            self.attached = True
            if was_detached:
                self._ramp = 0.0
            self.z_anchor = min(self.stand_z + 0.35, self.z_anchor + self.Z_STEP)
            self.k_z = min(4500.0, self.k_z + self.KZ_STEP)
            return self._status_locked("STRENGTHENED")

    def weaken(self) -> str:
        """Key 8: lower anchor and soften the elastic band."""
        with self._lock:
            self.z_anchor = max(self.stand_z - 0.10, self.z_anchor - self.Z_STEP)
            self.k_z = max(250.0, self.k_z - self.KZ_STEP)
            return self._status_locked("WEAKENED")

    def toggle(self) -> str:
        """Key 9: release or smoothly reattach the elastic band."""
        with self._lock:
            self.attached = not self.attached
            if self.attached:
                self._ramp = 0.0
                return self._status_locked("REATTACHED")
            self._last_fz = 0.0
            return self._status_locked("RELEASED")

    def status(self) -> str:
        with self._lock:
            return self._status_locked("STATUS")

    def _status_locked(self, tag: str) -> str:
        state = "ATTACHED" if self.attached else "RELEASED"
        pct = 100.0 * self._last_fz / max(self.weight, 1.0)
        return (
            f"[BAND {tag}] {state} | z_anchor={self.z_anchor:.3f} m | "
            f"k_z={self.k_z:.0f} N/m | Fz={self._last_fz:.1f} N ({pct:.0f}% wt)"
        )

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, dt: float) -> None:
        """Compute and write the world-frame elastic band wrench to pelvis."""
        pelvis_xfrc = data.body("pelvis").xfrc_applied

        with self._lock:
            if not self.attached:
                pelvis_xfrc[:] = 0.0
                self._last_fz = 0.0
                return

            if self._ramp < 1.0:
                self._ramp = min(1.0, self._ramp + dt / self.REATTACH_RAMP_S)

            ramp = self._ramp
            z_anchor = self.z_anchor
            k_z = self.k_z
            scale = k_z / self.DEFAULT_KZ

        # Pelvis world pose and 6D spatial velocity at CoM: [wx, wy, wz, vx, vy, vz]
        pos = data.body("pelvis").xpos
        rot = data.body("pelvis").xmat.reshape(3, 3)
        mujoco.mj_objectVelocity(
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.pelvis_id,
            self._vel6,
            0,
        )
        ang_vel = self._vel6[0:3]
        lin_vel = self._vel6[3:6]

        # 1. Upward-only vertical elastic band force (never pushes down, never launches)
        z_err = z_anchor - float(pos[2])
        if z_err > 0.0:
            c_z = self.DEFAULT_CZ * float(np.sqrt(max(scale, 0.25)))
            fz_raw = k_z * z_err - c_z * float(lin_vel[2])
            fz = float(np.clip(fz_raw, 0.0, 2.2 * self.weight))
        else:
            fz = 0.0

        # 2. Gentle overhead tether horizontal centering
        xy_err = self.anchor_xy - pos[0:2]
        k_xy = self.DEFAULT_KXY * scale
        c_xy = self.DEFAULT_CXY * float(np.sqrt(max(scale, 0.25)))
        fxy = np.clip(k_xy * xy_err - c_xy * lin_vel[0:2], -0.5 * self.weight, 0.5 * self.weight)

        # 3. Two-strap harness uprighting torque (roll & pitch only; tilt_err[2] == 0)
        pelvis_up = rot[:, 2]
        tilt_err = np.cross(pelvis_up, self._world_up)
        k_rp = self.DEFAULT_KRP * scale
        c_rp = self.DEFAULT_CRP * float(np.sqrt(max(scale, 0.25)))
        tau_rp = np.clip(
            k_rp * tilt_err[0:2] - c_rp * ang_vel[0:2],
            -120.0,
            120.0,
        )

        # 4. Gentle pelvis yaw hold so waist turns twist the torso, not the whole robot
        pelvis_fwd_xy = rot[0:2, 0]
        yaw_angle = float(np.arctan2(pelvis_fwd_xy[1], pelvis_fwd_xy[0]))
        k_yaw = self.DEFAULT_KYAW * scale
        c_yaw = self.DEFAULT_CYAW * float(np.sqrt(max(scale, 0.25)))
        tau_yaw = float(np.clip(-k_yaw * yaw_angle - c_yaw * float(ang_vel[2]), -30.0, 30.0))

        # Apply smoothly ramped wrench [Fx, Fy, Fz, Tx, Ty, Tz] in world frame
        pelvis_xfrc[0] = ramp * float(fxy[0])
        pelvis_xfrc[1] = ramp * float(fxy[1])
        pelvis_xfrc[2] = ramp * fz
        pelvis_xfrc[3] = ramp * float(tau_rp[0])
        pelvis_xfrc[4] = ramp * float(tau_rp[1])
        pelvis_xfrc[5] = ramp * tau_yaw

        with self._lock:
            self._last_fz = ramp * fz


# ---------------------------------------------------------------------------
# Upper-body demonstration routine
# ---------------------------------------------------------------------------

def build_upper_body_routine() -> List[Tuple[str, np.ndarray, float, float]]:
    """Return ordered list of (step_name, target_pose, move_duration, hold_duration).

    All joint angles are verified against g1_29dof.xml axes and limits:
    - shoulder_pitch < 0 raises the upper arm forward and overhead.
    - left_shoulder_roll > 0 and right_shoulder_roll < 0 abduct arms outward.
    - elbow = 0 bends the forearm 90 deg forward; +1.45 rad straightens it.
    - waist_yaw > 0 turns torso left; waist_yaw < 0 turns torso right.
    """
    right_arm_up = make_pose(
        {
            "right_shoulder_pitch": -2.50,
            "right_shoulder_roll": -0.25,
            "right_shoulder_yaw": 0.00,
            "right_elbow": 1.35,
        }
    )

    wave_position = make_pose(
        {
            "right_shoulder_pitch": -1.35,
            "right_shoulder_roll": -0.85,
            "right_shoulder_yaw": -0.30,
            "right_elbow": 0.10,
            "right_wrist_roll": 0.00,
            "right_wrist_pitch": 0.00,
            "right_wrist_yaw": 0.00,
        }
    )

    both_arms_up = make_pose(
        {
            "left_shoulder_pitch": -2.50,
            "left_shoulder_roll": 0.25,
            "left_shoulder_yaw": 0.00,
            "left_elbow": 1.35,
            "right_shoulder_pitch": -2.50,
            "right_shoulder_roll": -0.25,
            "right_shoulder_yaw": 0.00,
            "right_elbow": 1.35,
        }
    )

    waist_turn_left = make_pose(
        {
            "waist_yaw": 0.60,
        }
    )

    waist_turn_right = make_pose(
        {
            "waist_yaw": -0.60,
        }
    )

    arms_forward = make_pose(
        {
            "waist_yaw": 0.00,
            "left_shoulder_pitch": -1.55,
            "left_shoulder_roll": 0.15,
            "left_shoulder_yaw": 0.00,
            "left_elbow": 1.45,
            "right_shoulder_pitch": -1.55,
            "right_shoulder_roll": -0.15,
            "right_shoulder_yaw": 0.00,
            "right_elbow": 1.45,
        }
    )

    return [
        ("1/8 Stand", Q_STAND.copy(), 0.0, INITIAL_STAND_HOLD),
        ("2/8 Right arm up", right_arm_up, MOVE_DURATION, HOLD_DURATION),
        ("3/8 Wave position", wave_position, MOVE_DURATION, HOLD_DURATION),
        ("4/8 Both arms up", both_arms_up, MOVE_DURATION, HOLD_DURATION),
        ("5/8 Waist turn left", waist_turn_left, MOVE_DURATION, HOLD_DURATION),
        ("6/8 Waist turn right", waist_turn_right, MOVE_DURATION, HOLD_DURATION),
        ("7/8 Arms forward", arms_forward, MOVE_DURATION, HOLD_DURATION),
        ("8/8 Back to standing", Q_STAND.copy(), MOVE_DURATION, 0.0),
    ]


# ---------------------------------------------------------------------------
# Robot initialization & main simulation loop
# ---------------------------------------------------------------------------

def initialize_standing_state(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset the robot into the unlocked-knee standing pose just above the floor."""
    mujoco.mj_resetData(model, data)

    # Set floating base pose on pelvis freejoint (starts 2 mm above exact squat floor)
    pelvis_jnt_id = int(model.body("pelvis").jntadr[0])
    if pelvis_jnt_id >= 0 and model.jnt_type[pelvis_jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
        qpos_adr = int(model.jnt_qposadr[pelvis_jnt_id])
        data.qpos[qpos_adr : qpos_adr + 7] = [
            0.0,
            0.0,
            STAND_PELVIS_HEIGHT + 0.002,
            1.0,
            0.0,
            0.0,
            0.0,
        ]

    # Set all 29 actuated joints and actuator targets using named access
    for i, (joint_name, act_name) in enumerate(zip(JOINT_NAMES, ACTUATOR_NAMES)):
        data.joint(joint_name).qpos[0] = Q_STAND[i]
        data.actuator(act_name).ctrl[0] = Q_STAND[i]

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def run_simulation(scene_xml: Optional[Path] = None) -> None:
    """Launch the MuJoCo passive viewer and execute the G1 upper-body routine."""
    xml_path = DEFAULT_SCENE_XML if scene_xml is None else Path(scene_xml)
    print(f"Loading G1 model: {xml_path.expanduser()}")
    model = load_model_with_position_actuators(xml_path)
    data = mujoco.MjData(model)

    initialize_standing_state(model, data)
    balance = ActiveBalanceController(enabled=True)
    band = VirtualElasticBand(model, stand_z=STAND_PELVIS_HEIGHT, attached=False)

    blender = PoseBlender(initial_q=Q_STAND)
    routine = build_upper_body_routine()
    step_idx = 0
    hold_elapsed = 0.0
    routine_finished = False

    # Start step 0 ("1/8 Stand")
    first_name, first_pose, first_move_s, _ = routine[0]
    blender.start_transition(first_pose, duration=first_move_s, label=first_name)
    print(f"\nRoutine started -> {first_name}")
    print(balance.status())
    print(band.status())
    print(
        "Viewer keys: [6] Toggle active balance | "
        "[7] Lift/strengthen band | [8] Lower/weaken band | [9] Attach/release band\n"
    )

    balance_lock = threading.Lock()

    def key_callback(keycode: int) -> None:
        if keycode in KEY_BALANCE_TOGGLE:
            with balance_lock:
                print(balance.toggle())
        elif keycode in KEY_BAND_UP:
            print(band.strengthen())
        elif keycode in KEY_BAND_DOWN:
            print(band.weaken())
        elif keycode in KEY_BAND_TOGGLE:
            print(band.toggle())

    dt = float(model.opt.timestep)
    render_period = 1.0 / RENDER_HZ
    steps_per_frame = max(1, int(round(render_period / dt)))
    frame_sim_dt = steps_per_frame * dt

    # Pre-bind actuator views for fast, verified named writes
    actuator_views = [data.actuator(name) for name in ACTUATOR_NAMES]

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        # Position camera cleanly to frame the full standing humanoid
        viewer.cam.lookat[:] = [0.0, 0.0, 0.85]
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -12.0

        while viewer.is_running():
            frame_start = time.perf_counter()

            with viewer.lock():
                for _ in range(steps_per_frame):
                    # Advance pose blender & routine state machine
                    q_cmd = blender.step(dt)

                    if not routine_finished and blender.is_done:
                        current_hold = routine[step_idx][3]
                        hold_elapsed += dt
                        if hold_elapsed >= current_hold:
                            hold_elapsed = 0.0
                            step_idx += 1
                            if step_idx < len(routine):
                                name, target_pose, move_s, _ = routine[step_idx]
                                print(f"Routine -> {name}")
                                if step_idx == len(routine) - 1:
                                    return_to_stand(blender, duration=move_s)
                                else:
                                    blender.start_transition(
                                        target_pose,
                                        duration=move_s,
                                        label=name,
                                    )
                            else:
                                routine_finished = True
                                print(
                                    "Routine complete -> Holding standing pose "
                                    "(close window to exit)."
                                )

                    # Split stepping: kinematics -> active balance & optional band -> integrate
                    mujoco.mj_step1(model, data)
                    with balance_lock:
                        q_balanced = balance.apply(model, data, q_cmd, dt)
                    band.apply(model, data, dt)
                    for i, act_view in enumerate(actuator_views):
                        act_view.ctrl[0] = q_balanced[i]
                    mujoco.mj_step2(model, data)

            viewer.sync()

            # Pace simulation to real time and always yield briefly for UI responsiveness
            elapsed_wall = time.perf_counter() - frame_start
            sleep_time = frame_sim_dt - elapsed_wall
            time.sleep(sleep_time if sleep_time > 0.002 else 0.002)


if __name__ == "__main__":
    cli_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_simulation(cli_path)
