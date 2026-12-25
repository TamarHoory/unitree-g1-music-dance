"""Real human motion-capture dance routines for the Unitree G1 EDU (29-DOF).

Loads retargeted 60 FPS Unitree G1 (29-DOF) human dance CSVs from
``./mocap_dances/{medium_tempo,slow_tempo,fast_tempo}.csv`` (downloaded via
``download_dances.py`` from the public Hugging Face ``exptech/g1-moves``
dataset — real professional dancer mocap retargeted to G1 29-DOF).

Free-standing balance adaptation (works directly with unmodified
``g1_control.py`` + ``dance_sim.py`` + ``listen_routines.py``, NO harness):
  - Upper body (17 DOF: waist + both 7-DOF arms) plays the **real human dancer**
    joint trajectories directly, lightly smoothed and clamped inside G1 limits.
  - Lower body (12 DOF legs) extracts the real dancer's vertical knee bounce
    onto flat-footed squats (``hip_pitch + knee + ankle_pitch == 0``) so both
    feet remain firmly planted and never trip our standing balance controller.
  - Lateral hip sway from the mocap root trajectory drives ``com_offset_xy`` in
    sync with ``ActiveBalanceController``.
  - Loops seamlessly with cosine cross-fade and adapts playback speed to live BPM.
  - If a CSV is not downloaded yet, falls back cleanly to built-in smooth poses.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from g1_control import JOINT_NAMES, NUM_JOINTS, Q_STAND, make_pose


# ---------------------------------------------------------------------------
# Joint physical limits from unitree_mujoco/unitree_robots/g1/g1_29dof.xml
# ---------------------------------------------------------------------------

JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
    # Left leg (0-5)
    "left_hip_pitch_joint": (-2.5307, 2.8798),
    "left_hip_roll_joint": (-0.5236, 2.9671),
    "left_hip_yaw_joint": (-2.7576, 2.7576),
    "left_knee_joint": (-0.087267, 2.8798),
    "left_ankle_pitch_joint": (-0.87267, 0.5236),
    "left_ankle_roll_joint": (-0.2618, 0.2618),
    # Right leg (6-11)
    "right_hip_pitch_joint": (-2.5307, 2.8798),
    "right_hip_roll_joint": (-2.9671, 0.5236),
    "right_hip_yaw_joint": (-2.7576, 2.7576),
    "right_knee_joint": (-0.087267, 2.8798),
    "right_ankle_pitch_joint": (-0.87267, 0.5236),
    "right_ankle_roll_joint": (-0.2618, 0.2618),
    # Waist (12-14)
    "waist_yaw_joint": (-2.618, 2.618),
    "waist_roll_joint": (-0.52, 0.52),
    "waist_pitch_joint": (-0.52, 0.52),
    # Left arm (15-21)
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_roll_joint": (-1.97222, 1.97222),
    "left_wrist_pitch_joint": (-1.61443, 1.61443),
    "left_wrist_yaw_joint": (-1.61443, 1.61443),
    # Right arm (22-28)
    "right_shoulder_pitch_joint": (-3.0892, 2.6704),
    "right_shoulder_roll_joint": (-2.2515, 1.5882),
    "right_shoulder_yaw_joint": (-2.618, 2.618),
    "right_elbow_joint": (-1.0472, 2.0944),
    "right_wrist_roll_joint": (-1.97222, 1.97222),
    "right_wrist_pitch_joint": (-1.61443, 1.61443),
    "right_wrist_yaw_joint": (-1.61443, 1.61443),
}

MOCAP_DIR: Path = Path(__file__).resolve().parent / "mocap_dances"
MOCAP_SOURCE_FPS: float = 60.0
MOCAP_SUBSAMPLE: int = 6          # Default 60 FPS / 6 = 10 Hz keyframes (0.10 s)
MOCAP_MAX_SECONDS: float = 22.0   # Trim very long clips to a lively ~22 s loop

# Per-tempo playback tuning:
#   - slow_tempo   : relaxed 0.85x smooth speed (uses J_Dance7_Party)
#   - medium_tempo : crisp 1.05x pop groove (uses J_Dance0_StepTouch)
#   - fast_tempo   : super-fast rhythmic 1.45x speed @ 15 Hz + live BPM knee bounce (uses J_Dance5_Hype)
_TEMPO_PROFILE: Dict[str, Tuple[int, float, float, float]] = {
    # routine_key: (subsample, base_speed_mult, bounce_amp_rad, sway_amp_m)
    "slow_tempo": (6, 0.85, 0.00, 0.036),
    "medium_tempo": (6, 1.05, 0.02, 0.038),
    "fast_tempo": (4, 1.45, 0.09, 0.044),
}

_MOCAP_CACHE: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, str, int]]] = {}
_LOGGED_SOURCES: set[str] = set()


@dataclass(frozen=True)
class DanceKeyframe:
    """Single beat-timed dance keyframe with synced balance CoM weight target."""

    pose: np.ndarray
    beats: float
    duration: float
    com_offset_xy: Tuple[float, float] = (0.0, 0.0)
    label: str = ""


@dataclass(frozen=True)
class RoutineInfo:
    """Metadata and builder for a named dance routine."""

    key: str
    title: str
    artist: str
    default_bpm: float
    style: str
    aliases: Tuple[str, ...]
    build_keyframes: Callable[[float], List[DanceKeyframe]]
    build_poses: Callable[[float], List[Tuple[np.ndarray, float]]]


def beats_to_seconds(beats: float, bpm: float) -> float:
    """Convert a musical beat count to seconds at ``bpm``."""
    if bpm <= 0.0:
        raise ValueError(f"BPM must be positive, got {bpm}")
    return float(beats) * (60.0 / float(bpm))


def _flat_foot_squat(knee_angle: float) -> Dict[str, float]:
    """Symmetric leg angles keeping foot soles flat on the ground."""
    half = 0.5 * float(knee_angle)
    return {
        "left_hip_pitch": -half,
        "left_knee": float(knee_angle),
        "left_ankle_pitch": -half,
        "right_hip_pitch": -half,
        "right_knee": float(knee_angle),
        "right_ankle_pitch": -half,
    }


def _dance_pose(knee: float = 0.40, **overrides: float) -> np.ndarray:
    joint_map = _flat_foot_squat(knee)
    joint_map.update(overrides)
    return make_pose(joint_map)


def _kf(
    pose: np.ndarray,
    beats: float,
    bpm: float,
    com_x: float = 0.0,
    com_y: float = 0.0,
    label: str = "",
) -> DanceKeyframe:
    return DanceKeyframe(
        pose=pose,
        beats=float(beats),
        duration=beats_to_seconds(beats, bpm),
        com_offset_xy=(float(com_x), float(com_y)),
        label=label,
    )


def validate_pose_limits(pose: np.ndarray, margin: float = 0.02) -> None:
    """Raise ``ValueError`` if any joint angle approaches/exceeds g1_29dof limits."""
    if pose.shape != (NUM_JOINTS,):
        raise ValueError(f"Expected pose shape ({NUM_JOINTS},), got {pose.shape}")
    for i, name in enumerate(JOINT_NAMES):
        lo, hi = JOINT_LIMITS[name]
        val = float(pose[i])
        if val < lo + margin or val > hi - margin:
            raise ValueError(
                f"Joint '{name}' angle {val:.4f} rad outside safe range "
                f"[{lo + margin:.4f}, {hi - margin:.4f}]"
            )


def _clamp_pose_safe(pose: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """Clamp every joint cleanly inside G1's mechanical limits with a safety margin."""
    out = pose.copy()
    for i, name in enumerate(JOINT_NAMES):
        lo, hi = JOINT_LIMITS[name]
        out[i] = float(np.clip(out[i], lo + margin, hi - margin))
    return out


def _quat_xyzw_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def _load_mocap_trajectory(
    routine_key: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, str, int]]:
    """Load and balance-adapt a 60 FPS 36-col G1 mocap CSV from ``mocap_dances/``.

    Returns ``(poses[M, 29], com_xy[M, 2], clip_name, subsample)``,
    or ``None`` if the CSV file has not been downloaded yet.
    """
    if routine_key in _MOCAP_CACHE:
        return _MOCAP_CACHE[routine_key]

    csv_path = MOCAP_DIR / f"{routine_key}.csv"
    if not csv_path.exists():
        _MOCAP_CACHE[routine_key] = None
        return None

    subsample, _, _, sway_amp = _TEMPO_PROFILE.get(routine_key, (MOCAP_SUBSAMPLE, 1.0, 0.0, 0.036))

    meta_path = MOCAP_DIR / f"{routine_key}.txt"
    clip_name = meta_path.read_text(encoding="utf-8").strip() if meta_path.exists() else csv_path.stem

    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 36 or raw.shape[0] < 30:
        raise ValueError(
            f"Invalid mocap CSV '{csv_path}': expected (N>=30, 36), got {raw.shape}"
        )

    # Trim T-pose / standing intro and quiet outro using sustained 0.5 s upper-body
    # motion energy (ignores small pre-dance fidgeting so dancing starts immediately).
    upper_vel = np.linalg.norm(np.diff(raw[:, 7 + 12 : 7 + 29], axis=0), axis=1)
    if upper_vel.size >= 90:
        smooth_win = 31  # ~0.5 s at 60 FPS
        pad_v = smooth_win // 2
        v_pad = np.pad(upper_vel, (pad_v, pad_v), mode="edge")
        vel_smooth = np.convolve(v_pad, np.ones(smooth_win) / smooth_win, mode="valid")
        active_thresh = max(0.030, 0.35 * float(np.percentile(vel_smooth, 75)))
        active_idx = np.where(vel_smooth >= active_thresh)[0]
        if active_idx.size >= 60:
            start_f = int(active_idx[0])
            end_f = min(raw.shape[0], int(active_idx[-1]) + 1)
            raw = raw[start_f:end_f]

    max_frames = int(round(MOCAP_MAX_SECONDS * MOCAP_SOURCE_FPS))
    if raw.shape[0] > max_frames:
        raw = raw[:max_frames]

    # Subsample 60 FPS -> 10 Hz (slow/medium) or 15 Hz (crisp fast_tempo).
    sub = raw[::subsample]
    m = sub.shape[0]
    if m < 12:
        _MOCAP_CACHE[routine_key] = None
        return None

    # Extract local lateral sway from root position rotated into dancer's heading frame,
    # then high-pass filter so walking drift across the mocap floor doesn't shift CoM.
    root_xy = sub[:, 0:2]
    local_y = np.zeros(m, dtype=np.float64)
    for i in range(m):
        yaw = _quat_xyzw_to_yaw(
            float(sub[i, 3]), float(sub[i, 4]), float(sub[i, 5]), float(sub[i, 6])
        )
        dx = float(root_xy[i, 0] - root_xy[0, 0])
        dy = float(root_xy[i, 1] - root_xy[0, 1])
        local_y[i] = -math.sin(yaw) * dx + math.cos(yaw) * dy

    # Subtract a ~2.0 s moving mean to isolate rhythmic side-to-side hip sway.
    win = min(int(round(2.0 * MOCAP_SOURCE_FPS / subsample)) | 1, m if m % 2 == 1 else m - 1)
    if win >= 3:
        pad = win // 2
        padded = np.pad(local_y, (pad, pad), mode="edge")
        local_y = local_y - np.convolve(padded, np.ones(win) / win, mode="valid")

    sway_scale = max(0.08, float(np.percentile(np.abs(local_y), 90)))
    com_y = np.clip((local_y / sway_scale) * sway_amp, -0.045, 0.045)
    com_xy = np.zeros((m, 2), dtype=np.float64)
    com_xy[:, 1] = com_y

    # Build 29-DOF poses: real mocap upper body + flat-footed synced knee bounce.
    joints_raw = sub[:, 7:36]
    raw_knees = 0.5 * (joints_raw[:, 3] + joints_raw[:, 9])
    knee_med = float(np.median(raw_knees))
    knees = np.clip(0.42 + 0.55 * (raw_knees - knee_med), 0.30, 0.56)

    poses = np.zeros((m, NUM_JOINTS), dtype=np.float64)
    for i in range(m):
        q = Q_STAND.copy()
        k = float(knees[i])
        half_k = -0.5 * k
        q[0], q[3], q[4] = half_k, k, half_k
        q[6], q[9], q[10] = half_k, k, half_k

        # Real human waist (gently damped roll/pitch for rock-solid free standing)
        q[12] = float(np.clip(joints_raw[i, 12], -0.55, 0.55))          # waist_yaw
        q[13] = float(np.clip(0.65 * joints_raw[i, 13], -0.15, 0.15))   # waist_roll
        q[14] = float(np.clip(0.55 * joints_raw[i, 14], -0.12, 0.16))   # waist_pitch

        # Real human left & right 7-DOF arms directly from the mocap CSV!
        q[15:29] = joints_raw[i, 15:29]

        poses[i] = _clamp_pose_safe(q, margin=0.05)

    # Light temporal smoothing (stronger for smooth slow/medium, crisp for fast_tempo).
    if m >= 5:
        smooth = poses.copy()
        w_side = 0.12 if routine_key == "fast_tempo" else 0.25
        w_mid = 1.0 - 2.0 * w_side
        for i in range(1, m - 1):
            smooth[i] = w_side * poses[i - 1] + w_mid * poses[i] + w_side * poses[i + 1]
        poses = smooth

    # Blend the final ~0.6-0.8 s smoothly back to poses[0] for a seamless loop.
    fade_n = min(max(6, int(round(0.7 * MOCAP_SOURCE_FPS / subsample))), m // 4)
    if fade_n >= 2:
        for k_idx in range(fade_n):
            alpha = 0.5 * (1.0 - math.cos(math.pi * (k_idx + 1) / (fade_n + 1)))
            idx = m - fade_n + k_idx
            poses[idx] = (1.0 - alpha) * poses[idx] + alpha * poses[0]
            com_xy[idx] = (1.0 - alpha) * com_xy[idx] + alpha * com_xy[0]

    # Re-enforce exact flat-foot invariant and joint limits after smoothing/cross-fade.
    for i in range(m):
        k = float(np.clip(poses[i, 3], 0.30, 0.56))
        poses[i, 0] = -0.5 * k
        poses[i, 3] = k
        poses[i, 4] = -0.5 * k
        poses[i, 6] = -0.5 * k
        poses[i, 9] = k
        poses[i, 10] = -0.5 * k
        poses[i] = _clamp_pose_safe(poses[i], margin=0.05)

    result = (poses, com_xy, clip_name, subsample)
    _MOCAP_CACHE[routine_key] = result
    if routine_key not in _LOGGED_SOURCES:
        _LOGGED_SOURCES.add(routine_key)
        print(
            f"[dance_routines] Loaded real mocap '{clip_name}' for {routine_key} "
            f"({m} keyframes, {m * subsample / MOCAP_SOURCE_FPS:.1f} s base loop)",
            flush=True,
        )
    return result


def _build_mocap_keyframes(
    routine_key: str,
    bpm: float,
    nominal_bpm: float,
    fallback_builder: Callable[[float], List[DanceKeyframe]],
) -> List[DanceKeyframe]:
    """Build beat-scaled ``DanceKeyframe`` list from mocap CSV (or fallback)."""
    loaded = _load_mocap_trajectory(routine_key)
    if loaded is None:
        if routine_key not in _LOGGED_SOURCES:
            _LOGGED_SOURCES.add(routine_key)
            print(
                f"[dance_routines] '{MOCAP_DIR / (routine_key + '.csv')}' not found; "
                f"using built-in routine. Run 'python3 download_dances.py' for real mocap.",
                flush=True,
            )
        return fallback_builder(bpm)

    poses, com_xy, clip_name, subsample = loaded
    _, base_mult, bounce_amp, _ = _TEMPO_PROFILE.get(routine_key, (subsample, 1.0, 0.0, 0.036))

    dt_base = (subsample / MOCAP_SOURCE_FPS) / base_mult
    speed_scale = float(np.clip(float(bpm) / float(nominal_bpm), 0.72, 1.35))
    effective_bpm = float(nominal_bpm) * speed_scale
    step_beats = dt_base * (float(nominal_bpm) / 60.0)
    step_dur = beats_to_seconds(step_beats, effective_bpm)

    keyframes: List[DanceKeyframe] = [
        _kf(Q_STAND.copy(), 1.0, effective_bpm, 0.0, 0.0, "Stand ready")
    ]
    for i in range(poses.shape[0]):
        q = poses[i].copy()
        cy = float(com_xy[i, 1])

        # Add crisp beat-locked athletic knee bounce for fast/medium tempos
        # while strictly preserving flat-footed balance (hip + knee + ankle == 0).
        if bounce_amp > 0.0:
            t_s = i * step_dur
            beat_phase = 2.0 * math.pi * t_s * (float(bpm) / 60.0)
            k = float(np.clip(float(q[3]) + bounce_amp * math.sin(beat_phase), 0.28, 0.58))
            half_k = -0.5 * k
            q[0], q[3], q[4] = half_k, k, half_k
            q[6], q[9], q[10] = half_k, k, half_k
            if routine_key == "fast_tempo":
                # Extra rhythmic half-beat lateral hip groove on fast songs
                cy = float(np.clip(cy + 0.012 * math.sin(0.5 * beat_phase), -0.045, 0.045))

        keyframes.append(
            DanceKeyframe(
                pose=q,
                beats=step_beats,
                duration=step_dur,
                com_offset_xy=(float(com_xy[i, 0]), cy),
                label=f"{clip_name}[{i}]",
            )
        )
    return keyframes


# ---------------------------------------------------------------------------
# Built-in fallback routines (used only if mocap CSVs are not yet downloaded)
# ---------------------------------------------------------------------------

def _fallback_medium_tempo(bpm: float = 107.0) -> List[DanceKeyframe]:
    groove_left = _dance_pose(
        knee=0.48, waist_yaw=-0.18, waist_roll=-0.06, waist_pitch=0.03,
        left_shoulder_pitch=0.22, left_shoulder_roll=0.26, left_shoulder_yaw=-0.15, left_elbow=0.55,
        right_shoulder_pitch=-0.52, right_shoulder_roll=-0.24, right_shoulder_yaw=0.48, right_elbow=0.22,
    )
    center_up = _dance_pose(
        knee=0.34,
        left_shoulder_pitch=-0.28, left_shoulder_roll=0.30, left_shoulder_yaw=-0.28, left_elbow=0.42,
        right_shoulder_pitch=-0.28, right_shoulder_roll=-0.30, right_shoulder_yaw=0.28, right_elbow=0.42,
    )
    groove_right = _dance_pose(
        knee=0.48, waist_yaw=0.18, waist_roll=0.06, waist_pitch=0.03,
        left_shoulder_pitch=-0.52, left_shoulder_roll=0.24, left_shoulder_yaw=-0.48, left_elbow=0.22,
        right_shoulder_pitch=0.22, right_shoulder_roll=-0.26, right_shoulder_yaw=0.15, right_elbow=0.55,
    )
    clap_open = _dance_pose(
        knee=0.34,
        left_shoulder_pitch=-0.90, left_shoulder_roll=0.44, left_shoulder_yaw=-0.12, left_elbow=0.28,
        right_shoulder_pitch=-0.90, right_shoulder_roll=-0.44, right_shoulder_yaw=0.12, right_elbow=0.28,
    )
    clap_in = _dance_pose(
        knee=0.46,
        left_shoulder_pitch=-0.92, left_shoulder_roll=0.18, left_shoulder_yaw=-0.52, left_elbow=0.20,
        right_shoulder_pitch=-0.92, right_shoulder_roll=-0.18, right_shoulder_yaw=0.52, right_elbow=0.20,
    )
    return [
        _kf(Q_STAND.copy(), 1.0, bpm, 0.0, 0.0, "Stand ready"),
        _kf(groove_left, 2.0, bpm, 0.0, 0.040, "Pop groove left"),
        _kf(center_up, 1.0, bpm, 0.0, 0.0, "Center lift"),
        _kf(groove_right, 2.0, bpm, 0.0, -0.040, "Pop groove right"),
        _kf(clap_open, 1.0, bpm, 0.0, 0.025, "Open clap"),
        _kf(clap_in, 1.0, bpm, 0.0, 0.0, "Chest clap"),
        _kf(center_up, 1.0, bpm, 0.0, 0.0, "Flow back"),
    ]


def _fallback_slow_tempo(bpm: float = 89.0) -> List[DanceKeyframe]:
    sway_left = _dance_pose(
        knee=0.45, waist_yaw=0.14, waist_roll=-0.07,
        left_shoulder_pitch=-0.38, left_shoulder_roll=0.34, left_shoulder_yaw=-0.24, left_elbow=0.62,
        right_shoulder_pitch=-0.50, right_shoulder_roll=-0.22, right_shoulder_yaw=0.42, right_elbow=0.46,
    )
    sway_center = _dance_pose(
        knee=0.36,
        left_shoulder_pitch=-0.42, left_shoulder_roll=0.28, left_shoulder_yaw=-0.30, left_elbow=0.58,
        right_shoulder_pitch=-0.42, right_shoulder_roll=-0.28, right_shoulder_yaw=0.30, right_elbow=0.58,
    )
    sway_right = _dance_pose(
        knee=0.45, waist_yaw=-0.14, waist_roll=0.07,
        left_shoulder_pitch=-0.50, left_shoulder_roll=0.22, left_shoulder_yaw=-0.42, left_elbow=0.46,
        right_shoulder_pitch=-0.38, right_shoulder_roll=-0.34, right_shoulder_yaw=0.24, right_elbow=0.62,
    )
    return [
        _kf(Q_STAND.copy(), 1.0, bpm, 0.0, 0.0, "Stand ready"),
        _kf(sway_left, 2.0, bpm, 0.0, 0.040, "Soft sway left"),
        _kf(sway_center, 1.0, bpm, 0.0, 0.0, "Center rise"),
        _kf(sway_right, 2.0, bpm, 0.0, -0.040, "Soft sway right"),
        _kf(sway_center, 1.0, bpm, 0.0, 0.0, "Center rise"),
    ]


def _fallback_fast_tempo(bpm: float = 160.0) -> List[DanceKeyframe]:
    pump_left = _dance_pose(
        knee=0.33, waist_yaw=-0.14, waist_roll=-0.05,
        left_shoulder_pitch=-1.68, left_shoulder_roll=0.36, left_shoulder_yaw=-0.08, left_elbow=0.14,
        right_shoulder_pitch=-0.38, right_shoulder_roll=-0.26, right_shoulder_yaw=0.34, right_elbow=0.22,
    )
    bounce_mid = _dance_pose(
        knee=0.50,
        left_shoulder_pitch=-0.78, left_shoulder_roll=0.32, left_shoulder_yaw=-0.24, left_elbow=0.22,
        right_shoulder_pitch=-0.78, right_shoulder_roll=-0.32, right_shoulder_yaw=0.24, right_elbow=0.22,
    )
    pump_right = _dance_pose(
        knee=0.33, waist_yaw=0.14, waist_roll=0.05,
        left_shoulder_pitch=-0.38, left_shoulder_roll=0.26, left_shoulder_yaw=-0.34, left_elbow=0.22,
        right_shoulder_pitch=-1.68, right_shoulder_roll=-0.36, right_shoulder_yaw=0.08, right_elbow=0.14,
    )
    return [
        _kf(Q_STAND.copy(), 1.0, bpm, 0.0, 0.0, "Stand ready"),
        _kf(bounce_mid, 1.5, bpm, 0.0, 0.0, "Bounce ready"),
        _kf(pump_left, 1.5, bpm, 0.0, 0.032, "Fist-pump left"),
        _kf(bounce_mid, 1.0, bpm, 0.0, 0.0, "Bounce down"),
        _kf(pump_right, 1.5, bpm, 0.0, -0.032, "Fist-pump right"),
    ]


# ---------------------------------------------------------------------------
# Public routine builders (mocap-backed with automatic fallback)
# ---------------------------------------------------------------------------

def _keyframes_medium_tempo(bpm: float = 107.0) -> List[DanceKeyframe]:
    return _build_mocap_keyframes("medium_tempo", bpm, 107.0, _fallback_medium_tempo)


def routine_medium_tempo(bpm: float = 107.0) -> List[Tuple[np.ndarray, float]]:
    return [(kf.pose, kf.duration) for kf in _keyframes_medium_tempo(bpm)]


def _keyframes_slow_tempo(bpm: float = 89.0) -> List[DanceKeyframe]:
    return _build_mocap_keyframes("slow_tempo", bpm, 89.0, _fallback_slow_tempo)


def routine_slow_tempo(bpm: float = 89.0) -> List[Tuple[np.ndarray, float]]:
    return [(kf.pose, kf.duration) for kf in _keyframes_slow_tempo(bpm)]


def _keyframes_fast_tempo(bpm: float = 160.0) -> List[DanceKeyframe]:
    return _build_mocap_keyframes("fast_tempo", bpm, 160.0, _fallback_fast_tempo)


def routine_fast_tempo(bpm: float = 160.0) -> List[Tuple[np.ndarray, float]]:
    return [(kf.pose, kf.duration) for kf in _keyframes_fast_tempo(bpm)]


# ---------------------------------------------------------------------------
# Routine registry & lookup helpers (compatible with dance_sim & listen_routines)
# ---------------------------------------------------------------------------

ROUTINES: Dict[str, RoutineInfo] = {
    "medium_tempo": RoutineInfo(
        key="medium_tempo",
        title="Medium tempo",
        artist="Mocap: J_Dance0_StepTouch",
        default_bpm=107.0,
        style="Pop step-touch (exptech/g1-moves)",
        aliases=("1", "medium_tempo", "medium", "medium tempo", "oo_la_popa"),
        build_keyframes=_keyframes_medium_tempo,
        build_poses=routine_medium_tempo,
    ),
    "slow_tempo": RoutineInfo(
        key="slow_tempo",
        title="Slow tempo",
        artist="Mocap: J_Dance7_Party",
        default_bpm=89.0,
        style="Smooth slow party sway (exptech/g1-moves)",
        aliases=("2", "slow_tempo", "slow", "slow tempo", "despacito"),
        build_keyframes=_keyframes_slow_tempo,
        build_poses=routine_slow_tempo,
    ),
    "fast_tempo": RoutineInfo(
        key="fast_tempo",
        title="Fast tempo",
        artist="Mocap: J_Dance5_Hype",
        default_bpm=160.0,
        style="Very fast rhythmic hype (exptech/g1-moves)",
        aliases=("3", "fast_tempo", "fast", "fast tempo", "shake_it_off"),
        build_keyframes=_keyframes_fast_tempo,
        build_poses=routine_fast_tempo,
    ),
}

ROUTINE_ORDER: Tuple[str, ...] = ("medium_tempo", "slow_tempo", "fast_tempo")


def resolve_routine_name(name: str) -> str:
    """Resolve a routine key, menu number ('1'/'2'/'3'), or song alias."""
    normalized = str(name).strip().lower()
    for key, info in ROUTINES.items():
        if normalized == key or normalized == info.title.lower():
            return key
        for alias in info.aliases:
            if normalized == alias.lower():
                return key
    available = ", ".join(ROUTINES.keys())
    raise KeyError(f"Unknown dance routine '{name}'. Available: {available}")


def get_routine_keyframes(
    name: str,
    bpm: Optional[float] = None,
) -> Tuple[RoutineInfo, float, List[DanceKeyframe]]:
    """Return ``(RoutineInfo, active_bpm, keyframes)`` for ``name``."""
    key = resolve_routine_name(name)
    info = ROUTINES[key]
    active_bpm = info.default_bpm if bpm is None else float(bpm)
    if active_bpm <= 0.0:
        raise ValueError(f"BPM must be positive, got {active_bpm}")
    keyframes = info.build_keyframes(active_bpm)
    return info, active_bpm, keyframes
