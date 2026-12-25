"""Permanent PD control module for the Unitree G1 EDU (29-DOF) in MuJoCo.

Joint order (29 DOF, matching unitree_mujoco g1_29dof.xml):
    0-5   : Left leg  (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll)
    6-11  : Right leg (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll)
    12-14 : Waist     (waist_yaw, waist_roll, waist_pitch)
    15-21 : Left arm  (shoulder_pitch, shoulder_roll, shoulder_yaw, elbow,
                       wrist_roll, wrist_pitch, wrist_yaw)
    22-28 : Right arm (shoulder_pitch, shoulder_roll, shoulder_yaw, elbow,
                       wrist_roll, wrist_pitch, wrist_yaw)
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Joint & actuator naming (29-DOF Unitree G1)
# ---------------------------------------------------------------------------

JOINT_NAMES: Tuple[str, ...] = (
    # Left leg (0-5)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg (6-11)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (12-14)
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left arm (15-21)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # Right arm (22-28)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

ACTUATOR_NAMES: Tuple[str, ...] = tuple(
    name[:-6] if name.endswith("_joint") else name for name in JOINT_NAMES
)

NUM_JOINTS: int = len(JOINT_NAMES)
JOINT_INDEX: Dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}

# Semantic group slices for convenience and auditing
JOINT_GROUPS: Dict[str, slice] = {
    "left_leg": slice(0, 6),
    "right_leg": slice(6, 12),
    "legs": slice(0, 12),
    "waist": slice(12, 15),
    "left_arm": slice(15, 22),
    "right_arm": slice(22, 29),
    "arms": slice(15, 29),
}

# ---------------------------------------------------------------------------
# PD gains (Kp / Kd), grouped: legs strong, waist medium, arms weak
# Based on published Unitree G1 values (hip ~530-570, knee 270, ankle 130,
# waist ~150, arms ~20), paired with well-damped Kd for implicitfast.
# ---------------------------------------------------------------------------

LEG_KP: Tuple[float, ...] = (550.0, 550.0, 530.0, 270.0, 130.0, 130.0)
LEG_KD: Tuple[float, ...] = (16.0, 16.0, 14.0, 12.0, 8.0, 8.0)

WAIST_KP: Tuple[float, ...] = (150.0, 150.0, 150.0)
WAIST_KD: Tuple[float, ...] = (10.0, 10.0, 10.0)

ARM_KP: Tuple[float, ...] = (25.0, 25.0, 20.0, 20.0, 15.0, 15.0, 15.0)
ARM_KD: Tuple[float, ...] = (2.0, 2.0, 1.5, 1.5, 0.8, 0.8, 0.8)

KP: np.ndarray = np.array(
    LEG_KP + LEG_KP + WAIST_KP + ARM_KP + ARM_KP,
    dtype=np.float64,
)
KD: np.ndarray = np.array(
    LEG_KD + LEG_KD + WAIST_KD + ARM_KD + ARM_KD,
    dtype=np.float64,
)

# Fallback peak motor torques (Nm) matching Unitree G1 hardware specs,
# used only if the loaded XML omits actuator torque limits.
LEG_TORQUE_LIMITS: Tuple[float, ...] = (88.0, 88.0, 88.0, 139.0, 50.0, 50.0)
WAIST_TORQUE_LIMITS: Tuple[float, ...] = (88.0, 50.0, 50.0)
ARM_TORQUE_LIMITS: Tuple[float, ...] = (25.0, 25.0, 25.0, 25.0, 5.0, 5.0, 5.0)

TORQUE_LIMITS: np.ndarray = np.array(
    LEG_TORQUE_LIMITS
    + LEG_TORQUE_LIMITS
    + WAIST_TORQUE_LIMITS
    + ARM_TORQUE_LIMITS
    + ARM_TORQUE_LIMITS,
    dtype=np.float64,
)

assert len(KP) == NUM_JOINTS
assert len(KD) == NUM_JOINTS
assert len(TORQUE_LIMITS) == NUM_JOINTS

# ---------------------------------------------------------------------------
# Stable standing pose Q_STAND (slight athletic squat, flat feet, relaxed arms)
# Note on G1 elbow kinematics: in g1_29dof.xml, elbow=0 points the forearm
# forward (+X, 90 deg bent); positive elbow rotates the forearm down toward
# straight (+1.57 rad ~ straight down), so +1.05 rad is a natural relaxed bend.
# Note on legs: hip_pitch + knee + ankle_pitch = -0.20 + 0.40 - 0.20 = 0.0
# keeps the foot soles flat on the ground while keeping the knees unlocked.
# ---------------------------------------------------------------------------

STAND_PELVIS_HEIGHT: float = 0.781  # Straight-leg XML height 0.793 m minus ~12 mm squat

Q_STAND: np.ndarray = np.array(
    [
        # Left leg (0-5): slight squat, unlocked knee, flat foot
        -0.20, 0.00, 0.00, 0.40, -0.20, 0.00,
        # Right leg (6-11)
        -0.20, 0.00, 0.00, 0.40, -0.20, 0.00,
        # Waist (12-14): neutral upright
        0.00, 0.00, 0.00,
        # Left arm (15-21): relaxed at side, slightly abducted to avoid torso contact
        0.15, 0.20, 0.00, 1.05, 0.00, 0.00, 0.00,
        # Right arm (22-28): symmetric relaxed at side
        0.15, -0.20, 0.00, 1.05, 0.00, 0.00, 0.00,
    ],
    dtype=np.float64,
)

assert len(Q_STAND) == NUM_JOINTS


def get_pd_gains() -> Tuple[np.ndarray, np.ndarray]:
    """Return fresh copies of the 29-DOF (Kp, Kd) gain arrays."""
    return KP.copy(), KD.copy()


def make_pose(
    overrides: Optional[Mapping[str, float]] = None,
    base: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create a 29-DOF pose array from ``base`` (default: ``Q_STAND``) plus named overrides.

    Accepts either full joint names (``right_elbow_joint``) or actuator short
    names (``right_elbow``).
    """
    pose = Q_STAND.copy() if base is None else np.array(base, dtype=np.float64, copy=True)
    if pose.shape != (NUM_JOINTS,):
        raise ValueError(f"Expected pose shape ({NUM_JOINTS},), got {pose.shape}")

    if overrides:
        for name, value in overrides.items():
            if name in JOINT_INDEX:
                idx = JOINT_INDEX[name]
            elif f"{name}_joint" in JOINT_INDEX:
                idx = JOINT_INDEX[f"{name}_joint"]
            else:
                raise KeyError(f"Unknown G1 joint name: '{name}'")
            pose[idx] = float(value)

    return pose


# ---------------------------------------------------------------------------
# Smooth pose blending (cosine interpolation)
# ---------------------------------------------------------------------------

def cosine_blend(
    q_start: np.ndarray,
    q_target: np.ndarray,
    elapsed: float,
    duration: float,
) -> np.ndarray:
    """C1-smooth cosine interpolation between ``q_start`` and ``q_target``.

    Zero velocity at both endpoints prevents frame jumps when chaining moves.
    Safe when ``duration <= 0`` (immediately returns ``q_target``).
    """
    start = np.asarray(q_start, dtype=np.float64)
    target = np.asarray(q_target, dtype=np.float64)

    if duration <= 0.0 or elapsed >= duration:
        return target.copy()
    if elapsed <= 0.0:
        return start.copy()

    s = float(np.clip(elapsed / duration, 0.0, 1.0))
    alpha = 0.5 * (1.0 - math.cos(math.pi * s))
    return (1.0 - alpha) * start + alpha * target


class PoseBlender:
    """Stateful cosine pose interpolator driven by simulation timestep ``dt``.

    Starting each new transition from ``self.current_q`` guarantees there are
    no discontinuous frame jumps, and advancing strictly by positive ``dt``
    guarantees transitions complete cleanly without freezing mid-move.
    """

    def __init__(self, initial_q: Optional[np.ndarray] = None) -> None:
        init = Q_STAND.copy() if initial_q is None else np.array(initial_q, dtype=np.float64, copy=True)
        if init.shape != (NUM_JOINTS,):
            raise ValueError(f"Expected initial_q shape ({NUM_JOINTS},), got {init.shape}")

        self.start_q: np.ndarray = init.copy()
        self.target_q: np.ndarray = init.copy()
        self.current_q: np.ndarray = init.copy()
        self.elapsed: float = 0.0
        self.duration: float = 0.0
        self.active: bool = False
        self.label: str = "stand"

    @property
    def is_done(self) -> bool:
        """True when the current transition has reached its target pose."""
        return not self.active

    @property
    def progress(self) -> float:
        """Normalized transition progress in [0.0, 1.0]."""
        if not self.active or self.duration <= 0.0:
            return 1.0
        return float(np.clip(self.elapsed / self.duration, 0.0, 1.0))

    def start_transition(
        self,
        target_q: np.ndarray,
        duration: float = 2.5,
        label: str = "",
        from_q: Optional[np.ndarray] = None,
    ) -> None:
        """Begin a smooth cosine transition toward ``target_q``.

        If ``from_q`` is omitted, begins seamlessly from ``self.current_q``.
        """
        target = np.array(target_q, dtype=np.float64, copy=True)
        if target.shape != (NUM_JOINTS,):
            raise ValueError(f"Expected target_q shape ({NUM_JOINTS},), got {target.shape}")

        if from_q is not None:
            start = np.array(from_q, dtype=np.float64, copy=True)
            if start.shape != (NUM_JOINTS,):
                raise ValueError(f"Expected from_q shape ({NUM_JOINTS},), got {start.shape}")
            self.current_q = start.copy()
        else:
            start = self.current_q.copy()

        self.start_q = start
        self.target_q = target
        self.elapsed = 0.0
        self.duration = max(0.0, float(duration))
        self.label = label

        if self.duration <= 0.0:
            self.current_q = self.target_q.copy()
            self.active = False
        else:
            self.active = True

    def step(self, dt: float) -> np.ndarray:
        """Advance the blender by ``dt`` seconds and return the commanded pose."""
        if not self.active:
            return self.current_q.copy()

        step_dt = max(0.0, float(dt))
        self.elapsed += step_dt

        if self.elapsed >= self.duration:
            self.elapsed = self.duration
            self.current_q = self.target_q.copy()
            self.active = False
        else:
            self.current_q = cosine_blend(
                self.start_q,
                self.target_q,
                self.elapsed,
                self.duration,
            )

        return self.current_q.copy()


def return_to_stand(
    blender: PoseBlender,
    duration: float = 2.5,
    from_q: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Command ``blender`` to smoothly transition back to ``Q_STAND``.

    Args:
        blender: Active ``PoseBlender`` instance driving joint targets.
        duration: Transition time in seconds (default 2.5 s).
        from_q: Optional explicit starting pose; defaults to ``blender.current_q``
            for a jump-free transition.

    Returns:
        A copy of ``Q_STAND``.
    """
    blender.start_transition(
        Q_STAND,
        duration=duration,
        label="return_to_stand",
        from_q=from_q,
    )
    return Q_STAND.copy()


# ---------------------------------------------------------------------------
# Active free-standing balance controller (CoM + IMU Ankle/Hip/Waist strategy)
# ---------------------------------------------------------------------------

class ActiveBalanceController:
    """Closed-loop CoM + IMU active balance controller for free-standing Unitree G1.

    Stabilizes the 29-DOF robot without any external band during upper-body
    motions and weight-shifting dance moves by combining:
      1. Exact whole-body CoM tracking over the support polygon center
         (midpoint of left/right foot soles, +3.5 cm ahead of the ankles to
         match g1_29dof.xml foot contact spheres x in [-0.05, +0.12] m).
      2. Ankle strategy (pitch & roll) for primary inverted-pendulum recovery
         and critical damping.
      3. Hip strategy (pitch & roll) for pelvis attitude uprighting.
      4. Gentle waist counter-balance (pitch & roll) to offset arm reaches.
      5. Optional ``com_offset_xy`` target shift for rhythmic dance weight shifts.
    """

    # Foot sole center in each ankle_roll_link frame (spheres: x=-0.05..+0.12, z=-0.03)
    FOOT_SOLE_LOCAL_OFFSET: Tuple[float, float, float] = (0.035, 0.0, -0.03)

    # Sagittal (forward/backward X & pitch) balance gains
    KP_COM_X: float = 1.80          # rad / m   (ankle pitch)
    KD_COM_X: float = 0.45          # rad / (m/s)
    KI_COM_X: float = 0.60          # rad / (m*s)
    KP_PITCH_ANKLE: float = 0.55    # rad / rad
    KD_PITCH_ANKLE: float = 0.22    # s
    KP_PITCH_HIP: float = 0.35      # rad / rad (pelvis uprighting)
    KD_PITCH_HIP: float = 0.08      # s
    KP_COM_HIP_X: float = 0.25      # rad / m
    KP_WAIST_X: float = 0.80        # rad / m   (upper-body counter-lean)
    KD_WAIST_X: float = 0.15        # rad / (m/s)

    # Lateral (left/right Y & roll) balance gains
    KP_COM_Y: float = 1.40          # rad / m   (ankle roll)
    KD_COM_Y: float = 0.35          # rad / (m/s)
    KI_COM_Y: float = 0.40          # rad / (m*s)
    KP_ROLL_ANKLE: float = 0.45     # rad / rad
    KD_ROLL_ANKLE: float = 0.18     # s
    KP_ROLL_HIP: float = 0.30       # rad / rad (pelvis leveling)
    KD_ROLL_HIP: float = 0.06       # s
    KP_COM_HIP_Y: float = 0.25      # rad / m
    KP_WAIST_Y: float = 0.60        # rad / m   (lateral counter-lean)
    KD_WAIST_Y: float = 0.12        # rad / (m/s)

    # Clamps & smoothing
    INT_CLAMP_X: float = 0.08       # rad equivalent integral limit
    INT_CLAMP_Y: float = 0.06
    MAX_ANKLE_PITCH: float = 0.35   # rad
    MAX_ANKLE_ROLL: float = 0.22    # rad (within +/-0.26 joint limit)
    MAX_HIP_PITCH: float = 0.35     # rad
    MAX_HIP_ROLL: float = 0.25      # rad
    MAX_WAIST_PITCH: float = 0.22   # rad
    MAX_WAIST_ROLL: float = 0.22    # rad
    FILTER_TAU: float = 0.008       # s (~20 Hz smooth filter against contact noise)

    def __init__(self, enabled: bool = True) -> None:
        self.enabled: bool = bool(enabled)
        self._foot_offset: np.ndarray = np.array(
            self.FOOT_SOLE_LOCAL_OFFSET, dtype=np.float64
        )
        self._vel6: np.ndarray = np.zeros(6, dtype=np.float64)
        self._dq_filtered: np.ndarray = np.zeros(NUM_JOINTS, dtype=np.float64)
        self._int_x: float = 0.0
        self._int_y: float = 0.0
        self.last_com_err_xy: Tuple[float, float] = (0.0, 0.0)
        self.last_pitch_roll: Tuple[float, float] = (0.0, 0.0)
        self.grounded: bool = True

        # Cached indices for fast zero-overhead writes
        self._idx_l_hp = JOINT_INDEX["left_hip_pitch_joint"]
        self._idx_r_hp = JOINT_INDEX["right_hip_pitch_joint"]
        self._idx_l_hr = JOINT_INDEX["left_hip_roll_joint"]
        self._idx_r_hr = JOINT_INDEX["right_hip_roll_joint"]
        self._idx_l_ap = JOINT_INDEX["left_ankle_pitch_joint"]
        self._idx_r_ap = JOINT_INDEX["right_ankle_pitch_joint"]
        self._idx_l_ar = JOINT_INDEX["left_ankle_roll_joint"]
        self._idx_r_ar = JOINT_INDEX["right_ankle_roll_joint"]
        self._idx_w_roll = JOINT_INDEX["waist_roll_joint"]
        self._idx_w_pitch = JOINT_INDEX["waist_pitch_joint"]

    def reset(self) -> None:
        """Clear integral and filtered balance state."""
        self._dq_filtered[:] = 0.0
        self._int_x = 0.0
        self._int_y = 0.0
        self.last_com_err_xy = (0.0, 0.0)
        self.last_pitch_roll = (0.0, 0.0)

    def toggle(self) -> str:
        """Enable or disable active balance and return a human-readable status."""
        self.enabled = not self.enabled
        if not self.enabled:
            self.reset()
        return self.status("TOGGLED")

    def status(self, tag: str = "STATUS") -> str:
        state = "ON (FREE-STANDING)" if self.enabled else "OFF"
        ex, ey = self.last_com_err_xy
        pitch, roll = self.last_pitch_roll
        return (
            f"[BALANCE {tag}] {state} | "
            f"CoM_err=({ex * 100.0:+.1f}, {ey * 100.0:+.1f}) cm | "
            f"pitch={math.degrees(pitch):+.1f} deg, roll={math.degrees(roll):+.1f} deg"
        )

    def apply(
        self,
        model: object,
        data: object,
        q_nominal: np.ndarray,
        dt: float,
        com_offset_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """Return ``q_nominal`` adjusted with closed-loop active balance offsets.

        Call after ``mujoco.mj_step1(model, data)`` so kinematics are current.
        Pass ``com_offset_xy=(dx, dy)`` in the foot heading frame (meters) to
        intentionally shift weight while dancing (e.g. ``(0.0, +0.05)`` shifts
        weight left, ``(0.0, -0.05)`` shifts weight right).
        """
        q_out = np.array(q_nominal, dtype=np.float64, copy=True)
        if not self.enabled:
            return q_out

        import mujoco  # Lazy import keeps g1_control usable without MuJoCo

        # Compute exact whole-body CoM position & linear velocity
        mujoco.mj_subtreeVel(model, data)

        pelvis_body = data.body("pelvis")
        pelvis_id = int(model.body("pelvis").id)
        left_foot = data.body("left_ankle_roll_link")
        right_foot = data.body("right_ankle_roll_link")

        r_pelvis = pelvis_body.xmat.reshape(3, 3)
        r_left = left_foot.xmat.reshape(3, 3)
        r_right = right_foot.xmat.reshape(3, 3)

        # World-frame sole centers and support polygon midpoint
        left_sole = left_foot.xpos + r_left @ self._foot_offset
        right_sole = right_foot.xpos + r_right @ self._foot_offset
        support_center = 0.5 * (left_sole + right_sole)

        # Check whether the robot is upright and standing on the floor
        min_sole_z = min(float(left_sole[2]), float(right_sole[2]))
        pelvis_up = r_pelvis[:, 2]
        self.grounded = (min_sole_z < 0.06) and (float(pelvis_up[2]) > 0.5)

        if not self.grounded:
            # Decay smoothly when lifted in the air so feet stay calm
            self._int_x *= 0.98
            self._int_y *= 0.98
            self._dq_filtered *= 0.95
            return q_out + self._dq_filtered

        # Yaw-aligned foot heading frame (+fwd forward, +left left)
        fwd = 0.5 * (r_left[:, 0] + r_right[:, 0])
        fwd = np.array([float(fwd[0]), float(fwd[1]), 0.0], dtype=np.float64)
        fwd_norm = float(np.linalg.norm(fwd))
        if fwd_norm > 1e-6:
            fwd /= fwd_norm
        else:
            fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        left = np.array([-float(fwd[1]), float(fwd[0]), 0.0], dtype=np.float64)

        # Whole-body CoM error & velocity in foot heading frame
        com_pos = pelvis_body.subtree_com
        com_vel = pelvis_body.subtree_linvel
        com_rel = com_pos - support_center
        com_err_x = float(np.dot(com_rel, fwd)) - float(com_offset_xy[0])
        com_err_y = float(np.dot(com_rel, left)) - float(com_offset_xy[1])
        com_vel_x = float(np.dot(com_vel, fwd))
        com_vel_y = float(np.dot(com_vel, left))

        # Pelvis attitude (IMU-equivalent pitch & roll) and angular velocity
        pitch = math.atan2(float(np.dot(pelvis_up, fwd)), float(pelvis_up[2]))
        roll = math.atan2(-float(np.dot(pelvis_up, left)), float(pelvis_up[2]))

        mujoco.mj_objectVelocity(
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            pelvis_id,
            self._vel6,
            0,
        )
        ang_vel = self._vel6[0:3]
        roll_rate = float(np.dot(ang_vel, fwd))
        pitch_rate = float(np.dot(ang_vel, left))

        self.last_com_err_xy = (com_err_x, com_err_y)
        self.last_pitch_roll = (pitch, roll)

        # Clamped integral for zero steady-state CoM drift under static arm holds
        step_dt = max(0.0, float(dt))
        self._int_x = float(
            np.clip(
                self._int_x + self.KI_COM_X * com_err_x * step_dt,
                -self.INT_CLAMP_X,
                self.INT_CLAMP_X,
            )
        )
        self._int_y = float(
            np.clip(
                self._int_y + self.KI_COM_Y * com_err_y * step_dt,
                -self.INT_CLAMP_Y,
                self.INT_CLAMP_Y,
            )
        )

        # Sagittal (X / Pitch) corrections:
        #   com_err_x > 0 (too far forward) -> +ankle_pitch pushes body back,
        #   +hip_pitch pulls torso upright, -waist_pitch counter-leans torso back.
        dq_ap = float(
            np.clip(
                self.KP_COM_X * com_err_x
                + self.KD_COM_X * com_vel_x
                + self._int_x
                + self.KP_PITCH_ANKLE * pitch
                + self.KD_PITCH_ANKLE * pitch_rate,
                -self.MAX_ANKLE_PITCH,
                self.MAX_ANKLE_PITCH,
            )
        )
        dq_hp = float(
            np.clip(
                self.KP_PITCH_HIP * pitch
                + self.KD_PITCH_HIP * pitch_rate
                + self.KP_COM_HIP_X * com_err_x,
                -self.MAX_HIP_PITCH,
                self.MAX_HIP_PITCH,
            )
        )
        dq_wp = float(
            np.clip(
                -self.KP_WAIST_X * com_err_x - self.KD_WAIST_X * com_vel_x,
                -self.MAX_WAIST_PITCH,
                self.MAX_WAIST_PITCH,
            )
        )

        # Lateral (Y / Roll) corrections:
        #   com_err_y > 0 (too far left) -> -ankle_roll shifts legs right,
        #   +hip_roll keeps pelvis level, +waist_roll leans upper body right.
        #   roll > 0 (leaning right) -> +ankle_roll and +hip_roll push back left.
        dq_ar = float(
            np.clip(
                -self.KP_COM_Y * com_err_y
                - self.KD_COM_Y * com_vel_y
                - self._int_y
                + self.KP_ROLL_ANKLE * roll
                + self.KD_ROLL_ANKLE * roll_rate,
                -self.MAX_ANKLE_ROLL,
                self.MAX_ANKLE_ROLL,
            )
        )
        dq_hr = float(
            np.clip(
                self.KP_ROLL_HIP * roll
                + self.KD_ROLL_HIP * roll_rate
                + self.KP_COM_HIP_Y * com_err_y,
                -self.MAX_HIP_ROLL,
                self.MAX_HIP_ROLL,
            )
        )
        dq_wr = float(
            np.clip(
                self.KP_WAIST_Y * com_err_y + self.KD_WAIST_Y * com_vel_y,
                -self.MAX_WAIST_ROLL,
                self.MAX_WAIST_ROLL,
            )
        )

        # Assemble 29-DOF offset vector and apply smooth low-pass filter
        dq_raw = np.zeros(NUM_JOINTS, dtype=np.float64)
        dq_raw[self._idx_l_ap] = dq_ap
        dq_raw[self._idx_r_ap] = dq_ap
        dq_raw[self._idx_l_ar] = dq_ar
        dq_raw[self._idx_r_ar] = dq_ar
        dq_raw[self._idx_l_hp] = dq_hp
        dq_raw[self._idx_r_hp] = dq_hp
        dq_raw[self._idx_l_hr] = dq_hr
        dq_raw[self._idx_r_hr] = dq_hr
        dq_raw[self._idx_w_pitch] = dq_wp
        dq_raw[self._idx_w_roll] = dq_wr

        alpha = step_dt / (self.FILTER_TAU + step_dt) if step_dt > 0.0 else 1.0
        self._dq_filtered = (1.0 - alpha) * self._dq_filtered + alpha * dq_raw
        return q_out + self._dq_filtered
