# Unitree G1 (29-DOF) — Free-Standing Autonomous Music-Synced Humanoid Dance in MuJoCo

An end-to-end robotics and audio signal-processing project that makes a **29-DOF Unitree G1 EDU** humanoid robot stand and dance **freely without any harness** in **MuJoCo**, listening to music played through room speakers via a live physical microphone, classifying the song's tempo in real time, and performing real human motion-capture choreography synchronized to the live BPM.

---

## Demo Video

[![Unitree G1 Dancing to the Beat of a Song](https://img.youtube.com/vi/BRP5ThE6-u4/hqdefault.jpg)](https://www.youtube.com/watch?v=BRP5ThE6-u4)

▶ **Watch on YouTube (Unlisted):** [Unitree G1 Dancing to the Beat of a Song](https://www.youtube.com/watch?v=BRP5ThE6-u4)

---

## Highlights & Key Features

- **Harness-Free Free-Standing Balance (`g1_control.py`)**:
  - 29-DOF PD control with hardware-inspired grouped gains (strong legs, medium waist, compliant arms) and flat-foot squat kinematics (`hip_pitch + knee + ankle_pitch == 0`).
  - `ActiveBalanceController` combining Center-of-Mass (CoM) projection tracking, ankle/hip/waist feedback, and smooth rhythmic `com_offset_xy` weight-shift targets so dancing cooperates with balance instead of fighting it.
  - Smooth cosine-interpolated `PoseBlender` transitions with zero frame jumps and graceful `return_to_stand()`.
- **Acoustic Live Room-Microphone Beat & Tempo Detection (`beat2.py` + `listen_routines.py`)**:
  - Captures real acoustic room audio through PulseAudio (`parecord`) while explicitly rejecting `.monitor`/loopback sources to simulate real robot hearing.
  - **Primary neural tempo engine:** [DeepRhythm](https://github.com/bleugreen/deeprhythm) (PyTorch CNN + Harmonic Constant-Q Modulation) running on CPU in a non-blocking background worker thread (`_TempoWorker`) so audio capture and silence detection never stutter.
  - **Microphone-EQ-Invariant Percussive Octave Referee (`resolve_dance_octave`):** Uses dual-band Mel-filterbank **SuperFlux** (Böck & Widmer 2013) normalized autocorrelations to resolve the two classic MIR octave-error traps without hardcoding any songs:
    - *Half-time fast pop* (72–86 BPM, e.g., *Shake It Off* locked at 80 → **160 BPM**) via mid-band (`150–2500 Hz`) kick/snare/clap half-beat verification.
    - *Double-time slow ballads* (132–154 BPM, e.g., *drivers license* at 143 → **71.5 BPM**) via normalized high-band (`2500–8000 Hz`) percussive periodicity verification.
  - **Pure-NumPy MIR Fallback:** If `deeprhythm` is not installed, automatically falls back to Mel-band SuperFlux + Percival & Tzanetakis (2014) harmonic-comb & least-squares pulse-train scoring + Ellis (2007) log-normal tempo prior.
  - **Responsive State Machine:** 2 s quiet-room calibration with too-loud guard, fast ~2–3 s dance start with early tempo refinement, smooth mid-playlist routine switching, and ~1–1.5 s leaky-accumulator silence detection that handles warmed-up laptop fans without false freezes.
- **Real Human Motion-Capture Choreography (`download_dances.py` + `dance_routines.py`)**:
  - Downloads retargeted 60 FPS 29-DOF Unitree G1 dance trajectories directly from the public [`exptech/g1-moves`](https://huggingface.co/datasets/exptech/g1-moves) Hugging Face dataset (CC-BY-4.0, performed by Jasmine Coro):
    - **Slow tempo (`< 98 BPM`):** `J_Dance7_Party` played smoothly at `0.85×` relaxed pace.
    - **Medium tempo (`98–130 BPM`):** `J_Dance0_StepTouch` played at `1.05×` pop groove pace.
    - **Fast tempo (`> 130 BPM`):** `J_Dance5_Hype` played crisply at `1.45×` (`15 Hz`) with a live BPM-locked athletic knee bounce and lateral hip groove.
  - Plays the human dancer's authentic 17-DOF upper body (waist + both 7-DOF arms) while safely projecting vertical knee bounce and lateral pelvis sway onto flat-footed leg kinematics and `ActiveBalanceController` CoM targets, with automatic sustained-motion intro/outro trimming and cosine loop cross-fading.

---

## System Architecture

```text
Room Speakers ──(air)──► Physical Microphone (parecord, 44.1 kHz stereo)
                               │
                               ▼
              ┌────────────────────────────────┐
              │       listen_routines.py       │
              │  • 2 s quiet calibration       │
              │  • Dual-band Mel SuperFlux     │
              │  • Fast leaky silence stop     │
              │  • IDLE / DANCING state logic  │
              └──────────┬──────────┬──────────┘
                         │          │
        (async snapshot) ▼          ▼ (set_routine / set_bpm / stop_dancing)
              ┌────────────────┐  ┌──────────────────────────────┐
              │    beat2.py    │  │         dance_sim.py         │
              │  • DeepRhythm  │  │  • Thread-safe DanceEngine   │
              │  • Octave      │  │  • MuJoCo passive viewer     │
              │    Referee     │  │  • Keys 1/2/3/Space/6/7/8/9  │
              └────────────────┘  └──────────────┬───────────────┘
                                                 │
                              ┌──────────────────┴──────────────────┐
                              ▼                                     ▼
                  ┌──────────────────────┐              ┌───────────────────────┐
                  │   dance_routines.py  │              │     g1_control.py     │
                  │  • Mocap CSV loader  │              │  • 29-DOF PD gains    │
                  │  • Flat-foot bounce  │              │  • Q_STAND & blender  │
                  │  • Loop cross-fade   │              │  • ActiveBalanceCtrl  │
                  └──────────────────────┘              └───────────────────────┘
```

---

## Repository Contents

| File | Role |
|---|---|
| `g1_control.py` | Permanent 29-DOF Unitree G1 control module: PD gains (`KP`/`KD`), athletic standing pose (`Q_STAND`), `make_pose()`, cosine `PoseBlender`, `return_to_stand()`, and `ActiveBalanceController`. |
| `control_sim.py` | Standalone MuJoCo simulation loader, position-actuator builder, optional `VirtualElasticBand` (keys `6/7/8/9`), and basic upper-body verification routine. |
| `dance_routines.py` | Real human mocap dance loader (`mocap_dances/*.csv`), sustained-motion intro/outro trimmer, flat-foot knee & CoM sway adapter, BPM speed scaler, loop cross-fader, and built-in fallback poses. |
| `download_dances.py` | Zero-dependency downloader and 36-column CSV validator for real Unitree G1 29-DOF dance clips from Hugging Face (`exptech/g1-moves`). Supports `--list` and `--clip <slow|medium|fast> <CLIP>`. |
| `dance_sim.py` | Interactive free-standing MuJoCo dance simulator with thread-safe `DanceEngine` API (`set_routine`, `set_bpm`, `start_dancing`, `stop_dancing`) and keyboard controls (`1/2/3/Space/6/7/8/9`). |
| `beat2.py` | Tempo estimation engine: `OnsetStrengthExtractor` (40-band Mel SuperFlux), `TempoPredictor` (DeepRhythm CNN + microphone-EQ-invariant `resolve_dance_octave` + pure-NumPy MIR fallback), PulseAudio physical mic validator, and standalone mic/`--wav` diagnostic CLI. |
| `listen_routines.py` | Real-time room-microphone listener integrating `parecord`, `_TempoWorker` background inference, fast silence stop, and `dance_sim.py` live routine switching. |

---

## Unitree G1 (29-DOF) Joint Layout

Matches `unitree_mujoco/unitree_robots/g1/scene.xml` (`g1_29dof.xml`, pelvis standing height `0.781 m`):

- **0–5 (`left_leg`):** `hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_pitch`, `ankle_roll`
- **6–11 (`right_leg`):** `hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_pitch`, `ankle_roll`
- **12–14 (`waist`):** `waist_yaw`, `waist_roll`, `waist_pitch`
- **15–21 (`left_arm`):** `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw`
- **22–28 (`right_arm`):** `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw`

---

## Setup & Installation (Ubuntu 22.04 / Python 3.10)

### 1. Prerequisites
- [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco) cloned at `~/unitree_mujoco` (so `~/unitree_mujoco/unitree_robots/g1/scene.xml` exists).
- PulseAudio utilities (`parecord` and `pactl`, pre-installed on Ubuntu Desktop).

### 2. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv ~/.venvs/unitree
source ~/.venvs/unitree/bin/activate
pip install --upgrade pip
pip install mujoco numpy
```

Install CPU-only PyTorch and DeepRhythm for neural BPM detection (keeps install lightweight without 3 GB CUDA wheels):
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install deeprhythm
```

### 3. Download Real Human Mocap Dance Routines
```bash
python3 download_dances.py
```
This downloads and verifies `medium_tempo.csv` (`J_Dance0_StepTouch`), `slow_tempo.csv` (`J_Dance7_Party`), and `fast_tempo.csv` (`J_Dance5_Hype`) into `./mocap_dances/`.

To browse or swap any of the 28 available G1 dance clips from `exptech/g1-moves`:
```bash
python3 download_dances.py --list
python3 download_dances.py --clip fast J_Dance19_LetsGO
```

---

## Running the Project

### Autonomous Music-Synced Dancing (Live Room Microphone)
```bash
source ~/.venvs/unitree/bin/activate
python3 listen_routines.py
```
1. Wait 2 seconds in quiet room noise for baseline calibration (`Baseline RMS=... Play music!`).
2. Play a song from room speakers — within ~2–3 seconds the robot detects the tempo, selects the matching dance routine (`< 98 BPM` slow, `98–130 BPM` medium, `> 130 BPM` fast), and dances freely without a harness.
3. Stop the music — within ~1–1.5 seconds the robot detects silence and smoothly returns to `Q_STAND`.

### Manual Interactive Dance Mode (Keyboard Control)
```bash
python3 dance_sim.py
```
- `1` / `2` / `3`: Switch between Medium, Slow, and Fast routines
- `Space`: Start / Stop dancing (smooth return to standing)
- `6`: Toggle active balance controller ON / OFF
- `7` / `8` / `9`: Optional virtual elastic harness controls (starts released)

### Standalone Microphone BPM Diagnostic
```bash
python3 beat2.py
```

---

## Acknowledgments & Credits

- **Robot Model:** [Unitree Robotics — `unitree_mujoco`](https://github.com/unitreerobotics/unitree_mujoco) (Unitree G1 29-DOF)
- **Motion-Capture Dance Dataset:** [Experiential Technologies — `exptech/g1-moves`](https://huggingface.co/datasets/exptech/g1-moves) (CC-BY-4.0, performer: Jasmine Coro)
- **Neural Tempo Estimator:** [DeepRhythm (`bleugreen/deeprhythm`)](https://github.com/bleugreen/deeprhythm)
- **Signal Processing References:** Böck & Widmer (2013) *SuperFlux*; Percival & Tzanetakis (2014) *Streamlined Tempo Estimation*; Ellis (2007) *Beat Tracking by Dynamic Programming*
