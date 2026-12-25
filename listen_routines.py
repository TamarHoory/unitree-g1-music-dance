#!/usr/bin/env python3
"""Room-microphone dance selector for the Unitree G1 MuJoCo simulation.

Captures room audio from a validated PulseAudio microphone via `parecord`
(physical microphone through the air; `.monitor` loopback sources are rejected),
runs DeepRhythm + percussive metrical octave referee in a non-blocking
background thread, and drives `dance_sim.py` smoothly:

- 2 s quiet-room calibration (with too-loud guard)
- Fast start (~2-2.5 s after music begins) with early tempo refinement
- Clean BPM classification:
    * < 98 BPM     -> slow routine (Slow tempo / Cheap Thrills / drivers license)
    * 98 - 130 BPM -> medium routine (Medium tempo / או לה פופה)
    * > 130 BPM    -> fast routine (Fast tempo / Shake It Off)
- Smooth mid-playlist switching after ~3 s of sustained new tempo
- Fast silence stop (~1.0-1.5 s) returning smoothly to standing
"""

from __future__ import annotations

import argparse
from collections import deque
import math
import subprocess
import threading
import time
import wave

import numpy as np

from beat2 import (
    AUDIO_SR,
    CHANNELS,
    DEEPRHYTHM_CLIP_SEC,
    FPS,
    HOP,
    HOP_22K,
    MIN_AUDIO_SEC,
    RATE,
    OnsetStrengthExtractor,
    TempoPredictor,
    downsample_mono_2x,
    resolve_microphone_source,
)
import dance_routines
import dance_sim

# Timing & threshold configuration
CALIB_SEC = 2.0
CALIB_MAX_RMS = 700.0
ENVELOPE_SEC = 8.0
EVAL_INTERVAL_SEC = 0.60
START_CONFIRM_SEC = 0.25
EARLY_REFINE_SEC = 6.5
STOP_SILENCE_SEC = 1.0
STOP_NOFLUX_SEC = 1.5
IDLE_CLEAR_SEC = 2.0
SWITCH_CONFIRM_SEC = 3.0
SWITCH_VOTE_WINDOW = 6
SWITCH_MIN_VOTES = 4
SWITCH_CONF_MIN = 0.22
BOUNDARY_HYSTERESIS = 4.0
RMS_SMOOTH_TAU = 0.14
RMS_STOP_TAU = 0.18
FLUX_SMOOTH_TAU = 0.25
MUSIC_RMS_TAU = 2.0
BEAT_CONF_MIN = 0.15
TEMPO_SYNC_DEADBAND = 5.0


def _build_songs() -> list[tuple[float, str, str]]:
    """Resolve routine keys dynamically from dance_routines.ROUTINES."""
    available = getattr(dance_routines, "ROUTINES", {})

    def pick(keys: tuple[str, ...], fallback_key: str, fallback_title: str) -> tuple[str, str]:
        for key in keys:
            if key in available:
                info = available[key]
                return key, getattr(info, "title", fallback_title)
        return fallback_key, fallback_title

    slow_key, slow_title = pick(("slow_tempo", "despacito"), "slow_tempo", "Slow tempo")
    medium_key, medium_title = pick(("medium_tempo", "oo_la_popa"), "medium_tempo", "Medium tempo")
    fast_key, fast_title = pick(("fast_tempo", "shake_it_off"), "fast_tempo", "Fast tempo")
    return [
        (98.0, slow_key, slow_title),
        (130.0001, medium_key, medium_title),
        (float("inf"), fast_key, fast_title),
    ]


SONGS = _build_songs()


def song_for_bpm(bpm: float, current_song: str | None = None) -> tuple[str, str]:
    """Map <98 slow, 98-130 medium, >130 fast with gentle boundary hysteresis."""
    low_cut, high_cut = 98.0, 130.0
    if current_song == SONGS[0][1]:
        low_cut = 98.0 + BOUNDARY_HYSTERESIS
    elif current_song == SONGS[1][1]:
        low_cut = 98.0 - BOUNDARY_HYSTERESIS
        high_cut = 130.0 + BOUNDARY_HYSTERESIS
    elif current_song == SONGS[2][1]:
        high_cut = 130.0 - BOUNDARY_HYSTERESIS

    if bpm < low_cut:
        return SONGS[0][1], SONGS[0][2]
    if bpm <= high_cut:
        return SONGS[1][1], SONGS[1][2]
    return SONGS[2][1], SONGS[2][2]


def compute_rms_thresholds(baseline: float, music_rms: float = 0.0) -> tuple[float, float]:
    """Return (stop_thresh, start_thresh) relative to calibrated quiet baseline."""
    base = max(0.0, float(baseline))
    stop_thresh = base + max(90.0, 0.25 * base)
    if music_rms > base:
        adaptive = base + min(260.0, 0.16 * (float(music_rms) - base))
        stop_thresh = max(stop_thresh, adaptive)

    start_thresh = max(650.0, base * 1.80, stop_thresh + 170.0)
    stop_thresh = min(stop_thresh, start_thresh * 0.65)
    return float(stop_thresh), float(start_thresh)


class _TempoWorker:
    """Non-blocking background worker for DeepRhythm + octave-referee inference."""

    def __init__(self, predictor: TempoPredictor) -> None:
        self._predictor = predictor
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending: tuple[int, np.ndarray, list[float], list[float], list[float]] | None = None
        self._busy = False
        self._gen = 0
        self._latest: tuple[int, float | None, float] = (0, None, 0.0)
        self._seq = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def invalidate(self) -> None:
        """Discard any in-flight job from a song that just ended."""
        with self._lock:
            self._gen += 1
            self._pending = None

    def submit(
        self,
        audio_22k: np.ndarray,
        onset_env: list[float],
        mid_env: list[float],
        high_env: list[float],
    ) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._pending = (self._gen, audio_22k, onset_env, mid_env, high_env)
            self._busy = True
        self._event.set()
        return True

    def poll(self, last_seq: int) -> tuple[int, float | None, float] | None:
        with self._lock:
            seq, bpm, conf = self._latest
        if seq > last_seq:
            return seq, bpm, conf
        return None

    def close(self) -> None:
        self._stop = True
        self._event.set()

    def _run(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.5)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None:
                continue
            job_gen, audio_22k, onset_env, mid_env, high_env = job
            bpm, conf = self._predictor.estimate(
                audio_22k=audio_22k,
                onset_env=onset_env,
                mid_env=mid_env,
                high_env=high_env,
                sr=AUDIO_SR,
            )
            with self._lock:
                if job_gen == self._gen:
                    self._seq += 1
                    self._latest = (self._seq, bpm, conf)
                self._busy = False


def _parecord_process(mic_source: str) -> subprocess.Popen:
    """Open parecord on an explicitly validated physical microphone source."""
    return subprocess.Popen(
        [
            "parecord",
            "--device",
            mic_source,
            "--raw",
            "--format=s16le",
            f"--rate={RATE}",
            f"--channels={CHANNELS}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def record_microphone(seconds: float, output_path: str, mic_source: str) -> None:
    """Record N seconds from the validated physical microphone to a PCM16 WAV."""
    if not (1.0 <= seconds <= 60.0):
        raise ValueError("Recording length must be between 1 and 60 seconds.")

    proc = _parecord_process(mic_source)
    target_frames = int(round(seconds * RATE))
    written_frames = 0
    try:
        with wave.open(output_path, "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            while written_frames < target_frames:
                count = min(HOP, target_frames - written_frames)
                expected = count * CHANNELS * 2
                raw = proc.stdout.read(expected) if proc.stdout else b""
                if len(raw) < expected:
                    raise RuntimeError(
                        f"parecord ended early after {written_frames / RATE:.1f}s"
                    )
                wav.writeframesraw(raw)
                written_frames += count
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    print(
        f"Saved recording: {output_path} ({written_frames / RATE:.1f}s, "
        f"{RATE}Hz stereo PCM16, source={mic_source})",
        flush=True,
    )


def audio_thread(mic_source: str, predictor: TempoPredictor) -> None:
    """Capture room-microphone audio and drive the active DanceEngine."""
    while dance_sim._ACTIVE_ENGINE is None:
        time.sleep(0.2)
    engine = dance_sim._ACTIVE_ENGINE

    worker = _TempoWorker(predictor)
    proc = _parecord_process(mic_source)
    chunk_bytes = HOP * CHANNELS * 2
    window_frames = int(round(ENVELOPE_SEC * FPS))
    max_audio_chunks = int(math.ceil(DEEPRHYTHM_CLIP_SEC * AUDIO_SR / HOP_22K)) + 2
    min_audio_chunks = int(math.ceil(MIN_AUDIO_SEC * AUDIO_SR / HOP_22K))
    extractor = OnsetStrengthExtractor()

    rms_alpha = 1.0 - math.exp(-(1.0 / FPS) / RMS_SMOOTH_TAU)
    rms_stop_alpha = 1.0 - math.exp(-(1.0 / FPS) / RMS_STOP_TAU)
    flux_alpha = 1.0 - math.exp(-(1.0 / FPS) / FLUX_SMOOTH_TAU)
    music_alpha = 1.0 - math.exp(-(1.0 / FPS) / MUSIC_RMS_TAU)

    envelope: deque[float] = deque(maxlen=window_frames)
    mid_envelope: deque[float] = deque(maxlen=window_frames)
    high_envelope: deque[float] = deque(maxlen=window_frames)
    audio_chunks: deque[np.ndarray] = deque(maxlen=max_audio_chunks)
    bpm_history: deque[float] = deque(maxlen=4)
    switch_votes: deque[str] = deque(maxlen=SWITCH_VOTE_WINDOW)
    rms_hist: list[float] = []
    flux_hist: list[float] = []
    baseline: float | None = None
    base_flux = 0.30
    stop_thresh = 500.0
    start_thresh = 650.0
    music_rms = 0.0
    calib_until = time.time() + CALIB_SEC

    print(
        f"Calibrating 2 s of quiet room noise (source: {mic_source}, backend: {predictor.backend})...",
        flush=True,
    )
    state = "IDLE"
    current_song: str | None = None
    locked_bpm: float | None = None
    dance_started_at = 0.0
    loud_since: float | None = None
    quiet_accum = 0.0
    noflux_accum = 0.0
    idle_quiet_since: float | None = None
    candidate: str | None = None
    candidate_since: float | None = None
    early_refine_key: str | None = None
    early_refine_count = 0
    last_eval_submit = 0.0
    last_result_seq = 0
    last_status = 0.0
    start = time.time()
    prev_now = start
    bpm: float | None = None
    conf = 0.0
    rms_smooth = 0.0
    rms_stop = 0.0
    flux_smooth = 0.0
    frames = 0

    try:
        while True:
            raw = proc.stdout.read(chunk_bytes) if proc.stdout else b""
            if not raw or len(raw) < chunk_bytes:
                break

            samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
            mono = samples.reshape(-1, CHANNELS).mean(axis=1)
            rms = float(np.sqrt(np.mean(mono * mono)))
            if frames == 0:
                rms_smooth = rms
                rms_stop = rms
            else:
                rms_smooth = (1.0 - rms_alpha) * rms_smooth + rms_alpha * rms
                rms_stop = (1.0 - rms_stop_alpha) * rms_stop + rms_stop_alpha * rms

            flux, mid_flux, high_flux = extractor.process_bands(mono)
            flux_smooth = flux if frames == 0 else (1.0 - flux_alpha) * flux_smooth + flux_alpha * flux
            chunk_22k = downsample_mono_2x(mono)
            frames += 1
            now = time.time()
            frame_dt = max(0.0, min(0.1, now - prev_now))
            prev_now = now

            # 1. Quiet-room calibration with too-loud guard.
            if baseline is None:
                rms_hist.append(rms)
                if frames > 3:
                    flux_hist.append(flux)
                if now >= calib_until:
                    med = float(np.median(rms_hist))
                    if med > CALIB_MAX_RMS:
                        print(
                            f"Too loud to calibrate (RMS {med:.0f}), retrying in quiet...",
                            flush=True,
                        )
                        rms_hist.clear()
                        flux_hist.clear()
                        calib_until = now + CALIB_SEC
                    else:
                        baseline = med
                        base_flux = max(0.15, float(np.median(flux_hist)) if flux_hist else 0.30)
                        stop_thresh, start_thresh = compute_rms_thresholds(baseline)
                        envelope.clear()
                        mid_envelope.clear()
                        high_envelope.clear()
                        audio_chunks.clear()
                        bpm_history.clear()
                        switch_votes.clear()
                        rms_smooth = baseline
                        rms_stop = baseline
                        flux_smooth = base_flux
                        print(
                            f"Baseline RMS={baseline:.0f} (start>{start_thresh:.0f}, "
                            f"stop<{stop_thresh:.0f}, base_flux={base_flux:.2f} dB). Play music!",
                            flush=True,
                        )
                continue

            # Buffer active audio and band envelopes for tempo estimation.
            if state == "DANCING" or rms_smooth > stop_thresh:
                envelope.append(flux)
                mid_envelope.append(mid_flux)
                high_envelope.append(high_flux)
                audio_chunks.append(chunk_22k)

            # 2. Submit non-blocking inference every EVAL_INTERVAL_SEC once >= 2 s buffered.
            if (
                now - last_eval_submit >= EVAL_INTERVAL_SEC
                and len(audio_chunks) >= min_audio_chunks
            ):
                snapshot_audio = np.concatenate(list(audio_chunks))
                if worker.submit(
                    snapshot_audio,
                    list(envelope),
                    list(mid_envelope),
                    list(high_envelope),
                ):
                    last_eval_submit = now

            # Poll completed background estimate.
            new_estimate = False
            est_bpm: float | None = None
            polled = worker.poll(last_result_seq)
            if polled is not None:
                last_result_seq, est_bpm, est_conf = polled
                new_estimate = True
                conf = est_conf
                if est_bpm is not None and est_conf >= BEAT_CONF_MIN:
                    bpm_history.append(est_bpm)
                    bpm = float(np.median(bpm_history))
                elif not bpm_history:
                    bpm = est_bpm

            # Track active music loudness for room-relative stop detection.
            if state == "DANCING" and rms_smooth > baseline + max(50.0, 0.12 * baseline):
                music_rms = (
                    rms_smooth
                    if music_rms <= 0.0
                    else (1.0 - music_alpha) * music_rms + music_alpha * rms_smooth
                )

            stop_thresh, start_thresh = compute_rms_thresholds(
                baseline, music_rms if state == "DANCING" else 0.0
            )
            is_loud = rms_smooth >= start_thresh

            # Path 1 (fast silence stop): RMS dropped below stop_thresh (no flux gate,
            # because dB SuperFlux still jitters at 0.35-0.65 dB in quiet room noise).
            is_quiet = rms_stop <= stop_thresh

            # Path 2 (warmed-up laptop fan / steady room hum): RMS below 80% of start
            # threshold AND no strong musical onsets above steady room noise.
            noflux_rms_limit = max(stop_thresh + 140.0, start_thresh * 0.80)
            flux_quiet_limit = max(base_flux * 1.85, 0.55)
            no_onsets = rms_stop <= noflux_rms_limit and flux_smooth <= flux_quiet_limit
            beat_ok = bpm is not None and conf >= BEAT_CONF_MIN

            if state == "IDLE":
                if is_loud and beat_ok:
                    if loud_since is None:
                        loud_since = now
                else:
                    loud_since = None
                if is_quiet:
                    if idle_quiet_since is None:
                        idle_quiet_since = now
                else:
                    idle_quiet_since = None
                quiet_accum = 0.0
                noflux_accum = 0.0
            else:
                # Leaky silence accumulators prevent a single 11 ms click/bump from
                # resetting accumulated silence back to zero.
                if is_quiet:
                    quiet_accum = min(STOP_SILENCE_SEC + 0.5, quiet_accum + frame_dt)
                else:
                    quiet_accum = max(0.0, quiet_accum - 2.0 * frame_dt)

                if no_onsets:
                    noflux_accum = min(STOP_NOFLUX_SEC + 0.5, noflux_accum + frame_dt)
                else:
                    noflux_accum = max(0.0, noflux_accum - 2.0 * frame_dt)

            # 3. IDLE <-> DANCING state machine.
            if state == "IDLE":
                if is_quiet and idle_quiet_since is not None and now - idle_quiet_since >= IDLE_CLEAR_SEC:
                    worker.invalidate()
                    envelope.clear()
                    mid_envelope.clear()
                    high_envelope.clear()
                    audio_chunks.clear()
                    bpm_history.clear()
                    bpm = None
                    conf = 0.0

                if loud_since is not None and now - loud_since >= START_CONFIRM_SEC and beat_ok:
                    key, title = song_for_bpm(float(bpm))
                    print(f"Music! BPM={bpm:.1f} -> {title}", flush=True)
                    engine.set_routine(key, bpm=float(bpm), start=True)
                    current_song = key
                    locked_bpm = float(bpm)
                    dance_started_at = now
                    music_rms = max(rms_smooth, baseline)
                    state = "DANCING"
                    switch_votes.clear()
                    candidate = None
                    candidate_since = None
                    early_refine_key = None
                    early_refine_count = 0
                    loud_since = None
                    idle_quiet_since = None
                    quiet_accum = 0.0
                    noflux_accum = 0.0
            else:
                stop_for_silence = quiet_accum >= STOP_SILENCE_SEC
                stop_for_noflux = noflux_accum >= STOP_NOFLUX_SEC

                if stop_for_silence or stop_for_noflux:
                    reason = "Silence" if stop_for_silence else "Music ended"
                    print(f"{reason} -> stopping", flush=True)
                    engine.stop_dancing()
                    worker.invalidate()
                    state = "IDLE"
                    current_song = None
                    locked_bpm = None
                    music_rms = 0.0
                    loud_since = None
                    idle_quiet_since = None
                    quiet_accum = 0.0
                    noflux_accum = 0.0
                    candidate = None
                    candidate_since = None
                    early_refine_key = None
                    early_refine_count = 0
                    switch_votes.clear()
                    envelope.clear()
                    mid_envelope.clear()
                    high_envelope.clear()
                    audio_chunks.clear()
                    bpm_history.clear()
                    bpm = None
                    conf = 0.0
                elif new_estimate and is_loud and est_bpm is not None and conf >= SWITCH_CONF_MIN:
                    key, new_title = song_for_bpm(float(est_bpm), current_song=current_song)

                    # Fast early refinement during the first ~6.5 s (as the 2 s clip grows to 8 s).
                    if now - dance_started_at <= EARLY_REFINE_SEC and key != current_song:
                        if key == early_refine_key:
                            early_refine_count += 1
                        else:
                            early_refine_key = key
                            early_refine_count = 1
                        if early_refine_count >= 2:
                            new_bpm = float(est_bpm)
                            print(f"Refined BPM={new_bpm:.1f} -> {new_title}", flush=True)
                            engine.set_routine(key, bpm=new_bpm, start=True)
                            current_song = key
                            locked_bpm = new_bpm
                            bpm = new_bpm
                            bpm_history.clear()
                            bpm_history.append(new_bpm)
                            switch_votes.clear()
                            early_refine_key = None
                            early_refine_count = 0
                            continue
                    else:
                        early_refine_key = None
                        early_refine_count = 0

                    # Steady-state mid-playlist switching (requires sustained votes).
                    switch_votes.append(key)
                    if len(switch_votes) >= SWITCH_MIN_VOTES:
                        top_key = max(set(switch_votes), key=switch_votes.count)
                        top_count = switch_votes.count(top_key)
                        if top_key != current_song and top_count >= SWITCH_MIN_VOTES:
                            if candidate != top_key:
                                candidate = top_key
                                candidate_since = now
                            elif candidate_since is not None and now - candidate_since >= SWITCH_CONFIRM_SEC:
                                new_bpm = float(np.median(bpm_history)) if bpm_history else float(est_bpm)
                                _, switch_title = song_for_bpm(new_bpm)
                                print(f"Song change! BPM={new_bpm:.1f} -> {switch_title}", flush=True)
                                engine.set_routine(top_key, bpm=new_bpm, start=True)
                                current_song = top_key
                                locked_bpm = new_bpm
                                bpm = new_bpm
                                bpm_history.clear()
                                bpm_history.append(new_bpm)
                                switch_votes.clear()
                                candidate = None
                                candidate_since = None
                        else:
                            candidate = None
                            candidate_since = None

                    if key == current_song and locked_bpm is not None:
                        locked_bpm = 0.85 * locked_bpm + 0.15 * float(est_bpm)
                        if abs(float(engine.bpm) - locked_bpm) > TEMPO_SYNC_DEADBAND:
                            engine.set_bpm(float(locked_bpm))

            # 4. One-second status line.
            if now - last_status >= 1.0:
                last_status = now
                bpm_text = f"{bpm:.1f}" if bpm is not None else "None"
                print(
                    f"[{now - start:5.1f}s] {state} rms={rms_smooth:.0f} "
                    f"base={baseline:.0f} flux={flux_smooth:.2f} bpm={bpm_text} "
                    f"conf={conf:.2f} song={current_song}",
                    flush=True,
                )
    finally:
        worker.close()
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="G1 room-microphone dance routine selector")
    parser.add_argument(
        "--record-sec",
        type=float,
        help="Record N seconds from the validated microphone to a WAV file and exit",
    )
    parser.add_argument("--output", default="mic_sample.wav", help="Output WAV path for --record-sec")
    parser.add_argument("--mic-source", help="Explicit PulseAudio microphone source (not .monitor)")
    parser.add_argument("--no-neural", action="store_true", help="Use pure-NumPy MIR fallback instead of DeepRhythm")
    args = parser.parse_args()

    try:
        mic_source = resolve_microphone_source(args.mic_source)
    except (RuntimeError, ValueError) as exc:
        print(f"Microphone source error: {exc}", flush=True)
        return 2

    if args.record_sec is not None:
        try:
            record_microphone(args.record_sec, args.output, mic_source)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Recording failed: {exc}", flush=True)
            return 2
        return 0

    predictor = TempoPredictor(prefer_neural=not args.no_neural)
    print(f"Using room microphone: {mic_source} | BPM backend: {predictor.backend}", flush=True)
    threading.Thread(target=audio_thread, args=(mic_source, predictor), daemon=True).start()
    dance_sim.run_dance_simulation(auto_start=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
