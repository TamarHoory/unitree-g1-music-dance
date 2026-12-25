"""Interactive free-standing MuJoCo dance simulation for Unitree G1 EDU (29-DOF).

Builds directly on the unmodified ``g1_control.py`` and ``control_sim.py``
modules, using ``ActiveBalanceController`` with synced ``com_offset_xy`` weight
shifts so the robot dances freely WITHOUT any harness/band.

Viewer keyboard controls:
    1     : "Medium tempo" —  (107 BPM)
    2     : "Slow tempo"  —  (89 BPM)
    3     : "Fast tempo" —  (160 BPM)
    Space : Start / Stop dancing (smoothly returns to Q_STAND)
    6     : Toggle active balance controller ON / OFF
    7     : Lift / strengthen optional virtual elastic band
    8     : Lower / weaken optional virtual elastic band
    9     : Attach / release optional virtual elastic band (starts RELEASED)

External trigger interface (for future microphone beat/song detector):
    set_routine(name) -> switches routine seamlessly on the fly
    set_bpm(bpm)      -> updates live tempo without frame jumps
    start_dancing() / stop_dancing()
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np

from control_sim import (
    DEFAULT_SCENE_XML,
    KEY_BALANCE_TOGGLE,
    KEY_BAND_DOWN,
    KEY_BAND_TOGGLE,
    KEY_BAND_UP,
    RENDER_HZ,
    VirtualElasticBand,
    initialize_standing_state,
    load_model_with_position_actuators,
)
from dance_routines import (
    ROUTINE_ORDER,
    ROUTINES,
    DanceKeyframe,
    RoutineInfo,
    get_routine_keyframes,
    resolve_routine_name,
)
from g1_control import (
    ACTUATOR_NAMES,
    Q_STAND,
    STAND_PELVIS_HEIGHT,
    ActiveBalanceController,
    PoseBlender,
    cosine_blend,
    return_to_stand,
)

# ---------------------------------------------------------------------------
# Keyboard keycodes (top-row & numpad)
# ---------------------------------------------------------------------------

KEY_ROUTINE_1 = (ord("1"), 321)
KEY_ROUTINE_2 = (ord("2"), 322)
KEY_ROUTINE_3 = (ord("3"), 323)
KEY_SPACE = (ord(" "),)

INITIAL_SETTLE_S: float = 1.5     # Let CoM settle onto foot center before dancing
RETURN_TO_STAND_S: float = 1.5    # Smooth stop duration when Space pauses dancing


# ---------------------------------------------------------------------------
# Thread-safe dance state machine (ready for future audio/beat callbacks)
# ---------------------------------------------------------------------------

class DanceEngine:
    """Drives beat-synced dance routines with smooth pose & CoM interpolation.

    All control methods (``set_routine``, ``set_bpm``, ``start_dancing``,
    ``stop_dancing``, ``toggle_dancing``) are thread-safe so a future
    microphone song/beat detector can trigger them from another thread.
    """

    def __init__(
        self,
        initial_routine: str = "medium_tempo",
        initial_bpm: Optional[float] = None,
        auto_start: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.blender = PoseBlender(initial_q=Q_STAND)

        info, active_bpm, keyframes = get_routine_keyframes(
            initial_routine, bpm=initial_bpm
        )
        self.routine_info: RoutineInfo = info
        self.bpm: float = active_bpm
        self.keyframes: List[DanceKeyframe] = keyframes
        self.kf_index: int = 0

        # Smooth cosine interpolation state for CoM weight shift target
        self._com_start: np.ndarray = np.zeros(2, dtype=np.float64)
        self._com_target: np.ndarray = np.zeros(2, dtype=np.float64)
        self._com_current: np.ndarray = np.zeros(2, dtype=np.float64)
        self._com_elapsed: float = 0.0
        self._com_duration: float = 0.0

        self.dancing: bool = False
        self._pending_start: bool = bool(auto_start)
        self._settle_elapsed: float = 0.0

    def _begin_keyframe_locked(
        self,
        kf: DanceKeyframe,
        duration_override: Optional[float] = None,
    ) -> None:
        dur = kf.duration if duration_override is None else max(0.05, float(duration_override))
        self.blender.start_transition(kf.pose, duration=dur, label=kf.label)
        self._com_start = self._com_current.copy()
        self._com_target = np.array(kf.com_offset_xy, dtype=np.float64)
        self._com_elapsed = 0.0
        self._com_duration = dur

    def set_routine(
        self,
        name: str,
        bpm: Optional[float] = None,
        start: bool = True,
    ) -> str:
        """Select a routine by key, title, or '1'/'2'/'3' and blend smoothly into it."""
        key = resolve_routine_name(name)
        info, active_bpm, keyframes = get_routine_keyframes(key, bpm=bpm)

        with self._lock:
            self.routine_info = info
            self.bpm = active_bpm
            self.keyframes = keyframes
            self._pending_start = False

            if start:
                self.dancing = True
                # Start at keyframe 1 (first dance move after Q_STAND) so switching
                # feels immediate while cosine-blending seamlessly from current pose
                self.kf_index = 1 if len(keyframes) > 1 else 0
                self._begin_keyframe_locked(keyframes[self.kf_index])
            else:
                self.kf_index = 0

            return self._banner_locked("ROUTINE SELECTED")

    def set_bpm(self, bpm: float) -> str:
        """Update live tempo (BPM) smoothly without interrupting the current move."""
        new_bpm = float(bpm)
        if new_bpm <= 0.0:
            raise ValueError(f"BPM must be positive, got {new_bpm}")

        with self._lock:
            old_bpm = self.bpm
            self.bpm = new_bpm
            self.keyframes = self.routine_info.build_keyframes(new_bpm)

            # Rescale remaining duration of active transition proportionally
            if self.blender.active and self.blender.duration > 0.0:
                ratio = old_bpm / new_bpm
                self.blender.elapsed *= ratio
                self.blender.duration *= ratio
                self._com_elapsed *= ratio
                self._com_duration *= ratio

            return (
                f"[TEMPO] {self.routine_info.title} ({self.routine_info.artist}) -> "
                f"{self.bpm:.1f} BPM"
            )

    def start_dancing(self) -> str:
        """Start or resume dancing the currently selected routine smoothly."""
        with self._lock:
            self._pending_start = False
            if self.dancing:
                return self._banner_locked("ALREADY DANCING")
            self.dancing = True
            self.kf_index = 1 if len(self.keyframes) > 1 else 0
            self._begin_keyframe_locked(self.keyframes[self.kf_index])
            return self._banner_locked("DANCING STARTED")

    def stop_dancing(self) -> str:
        """Stop dancing and blend smoothly back to Q_STAND."""
        with self._lock:
            self._pending_start = False
            self.dancing = False
            return_to_stand(self.blender, duration=RETURN_TO_STAND_S)
            self._com_start = self._com_current.copy()
            self._com_target = np.zeros(2, dtype=np.float64)
            self._com_elapsed = 0.0
            self._com_duration = RETURN_TO_STAND_S
            return (
                f"[DANCE STOPPED] Smoothly returning to Q_STAND "
                f"(selected: {self.routine_info.title}, {self.bpm:.0f} BPM)"
            )

    def toggle_dancing(self) -> str:
        """Spacebar handler: toggle between dancing and smooth standing."""
        with self._lock:
            is_active = self.dancing or self._pending_start
        return self.stop_dancing() if is_active else self.start_dancing()

    def _banner_locked(self, tag: str) -> str:
        return (
            f"[{tag}] {self.routine_info.title} — {self.routine_info.artist} "
            f"| {self.bpm:.0f} BPM ({self.routine_info.style})"
        )

    def step(self, dt: float) -> Tuple[np.ndarray, Tuple[float, float]]:
        """Advance pose and CoM blenders by ``dt`` seconds."""
        step_dt = max(0.0, float(dt))

        with self._lock:
            if self._pending_start:
                self._settle_elapsed += step_dt
                if self._settle_elapsed >= INITIAL_SETTLE_S:
                    self._pending_start = False
                    self.dancing = True
                    self.kf_index = 1 if len(self.keyframes) > 1 else 0
                    self._begin_keyframe_locked(self.keyframes[self.kf_index])
                    print(self._banner_locked("NOW DANCING"))

            q_cmd = self.blender.step(step_dt)

            # Advance CoM weight-shift cosine blend in lockstep
            if self._com_duration > 0.0:
                self._com_elapsed += step_dt
                if self._com_elapsed >= self._com_duration:
                    self._com_elapsed = self._com_duration
                    self._com_current = self._com_target.copy()
                    self._com_duration = 0.0
                else:
                    self._com_current = cosine_blend(
                        self._com_start,
                        self._com_target,
                        self._com_elapsed,
                        self._com_duration,
                    )
            else:
                self._com_current = self._com_target.copy()

            # Advance seamlessly to next keyframe when current move completes
            if self.dancing and self.blender.is_done:
                self.kf_index += 1
                if self.kf_index >= len(self.keyframes):
                    # Loop seamlessly: last keyframe already returned to Q_STAND,
                    # so resume immediately at keyframe 1 without pausing!
                    self.kf_index = 1 if len(self.keyframes) > 1 else 0
                self._begin_keyframe_locked(self.keyframes[self.kf_index])

            com_xy = (float(self._com_current[0]), float(self._com_current[1]))
            return q_cmd, com_xy


# ---------------------------------------------------------------------------
# Module-level hook API for future microphone song/beat detector integration
# ---------------------------------------------------------------------------

_ACTIVE_ENGINE: Optional[DanceEngine] = None


def set_routine(name: str, bpm: Optional[float] = None, start: bool = True) -> str:
    """Switch the active dance simulation to routine ``name`` (thread-safe)."""
    if _ACTIVE_ENGINE is None:
        raise RuntimeError("No active DanceEngine. Launch dance_sim first.")
    msg = _ACTIVE_ENGINE.set_routine(name, bpm=bpm, start=start)
    print(msg)
    return msg


def set_bpm(bpm: float) -> str:
    """Update the active dance simulation tempo in BPM (thread-safe)."""
    if _ACTIVE_ENGINE is None:
        raise RuntimeError("No active DanceEngine. Launch dance_sim first.")
    msg = _ACTIVE_ENGINE.set_bpm(bpm)
    print(msg)
    return msg


def start_dancing() -> str:
    """Start or resume dancing on the active engine."""
    if _ACTIVE_ENGINE is None:
        raise RuntimeError("No active DanceEngine. Launch dance_sim first.")
    msg = _ACTIVE_ENGINE.start_dancing()
    print(msg)
    return msg


def stop_dancing() -> str:
    """Stop dancing and smoothly return to Q_STAND."""
    if _ACTIVE_ENGINE is None:
        raise RuntimeError("No active DanceEngine. Launch dance_sim first.")
    msg = _ACTIVE_ENGINE.stop_dancing()
    print(msg)
    return msg


# ---------------------------------------------------------------------------
# Simulation launcher
# ---------------------------------------------------------------------------

def _print_menu() -> None:
    print("\n================ Unitree G1 Dance Studio ================")
    for idx, key in enumerate(ROUTINE_ORDER, start=1):
        info = ROUTINES[key]
        print(f"  [{idx}] {info.title} — {info.artist} ({info.default_bpm:.0f} BPM, {info.style})")
    print("---------------------------------------------------------")
    print("  [Space] Start / Stop dancing (smooth return to Q_STAND)")
    print("  [6]     Toggle active balance controller ON / OFF")
    print("  [7]     Lift / strengthen optional elastic band")
    print("  [8]     Lower / weaken optional elastic band")
    print("  [9]     Attach / release optional elastic band")
    print("=========================================================\n")


def run_dance_simulation(
    scene_xml: Optional[Path] = None,
    initial_routine: str = "medium_tempo",
    initial_bpm: Optional[float] = None,
    auto_start: bool = True,
) -> None:
    """Launch the MuJoCo viewer and run the interactive G1 dance controller."""
    global _ACTIVE_ENGINE

    xml_path = DEFAULT_SCENE_XML if scene_xml is None else Path(scene_xml)
    print(f"Loading G1 model: {xml_path.expanduser()}")
    model = load_model_with_position_actuators(xml_path)
    data = mujoco.MjData(model)

    initialize_standing_state(model, data)
    balance = ActiveBalanceController(enabled=True)
    band = VirtualElasticBand(model, stand_z=STAND_PELVIS_HEIGHT, attached=False)

    engine = DanceEngine(
        initial_routine=initial_routine,
        initial_bpm=initial_bpm,
        auto_start=auto_start,
    )
    _ACTIVE_ENGINE = engine

    _print_menu()
    print(balance.status())
    print(band.status())
    if auto_start:
        print(
            f"Settling standing balance ({INITIAL_SETTLE_S:.1f} s) before starting: "
            f"{engine.routine_info.title} ({engine.bpm:.0f} BPM)...\n"
        )
    else:
        print("Standing ready — press [1], [2], [3] or [Space] to dance.\n")

    balance_lock = threading.Lock()
    restore_geom_frames = 0

    def key_callback(keycode: int) -> None:
        nonlocal restore_geom_frames
        if keycode in KEY_ROUTINE_1:
            restore_geom_frames = 5
            print(engine.set_routine("medium_tempo", start=True))
        elif keycode in KEY_ROUTINE_2:
            restore_geom_frames = 5
            print(engine.set_routine("slow_tempo", start=True))
        elif keycode in KEY_ROUTINE_3:
            restore_geom_frames = 5
            print(engine.set_routine("fast_tempo", start=True))
        elif keycode in KEY_SPACE:
            print(engine.toggle_dancing())
        elif keycode in KEY_BALANCE_TOGGLE:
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

    actuator_views = [data.actuator(name) for name in ACTUATOR_NAMES]

    try:
        with mujoco.viewer.launch_passive(
            model, data, key_callback=key_callback
        ) as viewer:
            viewer.cam.lookat[:] = [0.0, 0.0, 0.85]
            viewer.cam.distance = 2.6
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -12.0

            while viewer.is_running():
                frame_start = time.perf_counter()

                with viewer.lock():
                    # Prevent MuJoCo's built-in 1/2/3 geom-group toggles from hiding G1 meshes
                    if restore_geom_frames > 0:
                        viewer.opt.geomgroup[0] = 1
                        viewer.opt.geomgroup[1] = 1
                        viewer.opt.geomgroup[2] = 1
                        restore_geom_frames -= 1

                    for _ in range(steps_per_frame):
                        q_cmd, com_xy = engine.step(dt)

                        mujoco.mj_step1(model, data)
                        with balance_lock:
                            q_balanced = balance.apply(
                                model,
                                data,
                                q_cmd,
                                dt,
                                com_offset_xy=com_xy,
                            )
                        band.apply(model, data, dt)
                        for i, act_view in enumerate(actuator_views):
                            act_view.ctrl[0] = q_balanced[i]
                        mujoco.mj_step2(model, data)

                viewer.sync()

                elapsed_wall = time.perf_counter() - frame_start
                sleep_time = frame_sim_dt - elapsed_wall
                time.sleep(sleep_time if sleep_time > 0.002 else 0.002)
    finally:
        _ACTIVE_ENGINE = None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unitree G1 (29-DOF) free-standing MuJoCo dance simulator."
    )
    parser.add_argument(
        "scene_xml",
        nargs="?",
        default=None,
        help="Optional override path to MuJoCo scene.xml",
    )
    parser.add_argument(
        "--routine",
        default="medium_tempo",
        help="Initial routine: 1/medium_tempo, 2/slow_tempo, 3/fast_tempo",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="Optional BPM override for the initial routine",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Start in standing pose and wait for 1/2/3 or Space before dancing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_dance_simulation(
        scene_xml=Path(args.scene_xml) if args.scene_xml else None,
        initial_routine=args.routine,
        initial_bpm=args.bpm,
        auto_start=not args.wait,
    )
