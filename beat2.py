#!/usr/bin/env python3
"""Live room-microphone BPM tracker powered by DeepRhythm + percussive octave referee.

Primary tempo engine:
  - **DeepRhythm** (`bleugreen/deeprhythm`, PyTorch CNN + Harmonic Constant-Q
    Modulation): locks onto the exact metrical grid with high stability (~0.12 s
    on CPU).
  - **Percussive Metrical Octave Referee (`resolve_dance_octave`)**: uses
    dual-band Mel SuperFlux (`mid: 150-2500 Hz`, `high: 2500-8000 Hz`) from the
    exact same STFT pass to resolve the two classic music-perception octave cases
    without hardcoding any song:
      1. Half-time fast pop (72-86 BPM, e.g. Shake It Off at 80 -> 160 BPM):
         doubles when strong percussive drum/clap hits fall on every half-beat.
      2. Double-time slow ballads (132-165 BPM, e.g. drivers license at 143 ->
         71.5 BPM): halves when the song lacks a real periodic percussive
         drum/snare/hi-hat groove at that fast rate.

Automatic fallback (if `deeprhythm` is not installed yet):
  - Pure-NumPy Mel-band SuperFlux + Percival & Tzanetakis (2014) estimator.

Audio is always captured from a validated physical PulseAudio microphone via
`parecord` (room air capture; `.monitor` loopback sources are rejected).
"""

from __future__ import annotations

import argparse
from collections import deque
import math
import subprocess
import sys
import time
import warnings
import wave

import numpy as np

# Suppress harmless PyTorch padding='same' notice inside DeepRhythm's conv layers.
warnings.filterwarnings("ignore", message="Using padding='same'", category=UserWarning)

# Audio & STFT parameters (44.1 kHz capture, 22.05 kHz neural audio buffer)
RATE = 44100
AUDIO_SR = 22050
N_FFT = 2048
HOP = 512
HOP_22K = HOP // 2  # 256 samples per chunk at 22.05 kHz
CHANNELS = 2
FPS = RATE / HOP  # 86.1328125 frames/sec

# DeepRhythm window parameters
DEEPRHYTHM_CLIP_SEC = 8.05
MIN_AUDIO_SEC = 2.0

# Mel filterbank & SuperFlux parameters
N_MELS = 40
FMIN = 80.0
FMAX = 8000.0
TOP_DB = 80.0
REF_DECAY_DB_PER_SEC = 3.0
SUPERFLUX_LAG = 2

# Fallback tempo estimation parameters
WINDOW_SEC = 8.0
MIN_WINDOW_SEC = 2.5
MIN_BPM = 55.0
MAX_BPM = 195.0
PRIOR_CENTER_BPM = 120.0
PRIOR_SIGMA_OCTAVES = 0.72


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """Construct a Slaney area-normalized HTK Mel filterbank (n_mels, n_fft//2 + 1)."""
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)

    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(min(fmax, sr / 2.0))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float64)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        f_left = hz_pts[m]
        f_center = hz_pts[m + 1]
        f_right = hz_pts[m + 2]
        lower = (fft_freqs - f_left) / max(f_center - f_left, 1e-9)
        upper = (f_right - fft_freqs) / max(f_right - f_center, 1e-9)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / max(f_right - f_left, 1e-9)
        fb[m] = tri * enorm
    return fb


def _mel_band_centers(n_mels: int = N_MELS, fmin: float = FMIN, fmax: float = FMAX) -> list[float]:
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(fmax)
    return [
        _mel_to_hz(mel_min + (mel_max - mel_min) * (i + 1) / (n_mels + 1))
        for i in range(n_mels)
    ]


class OnsetStrengthExtractor:
    """Streaming Mel-band log-power SuperFlux extractor (full + mid + high bands)."""

    def __init__(self) -> None:
        self._audio_buf = np.zeros(N_FFT, dtype=np.float64)
        self._window = np.hanning(N_FFT)
        self._mel_fb = build_mel_filterbank(RATE, N_FFT, N_MELS, FMIN, FMAX)
        self._mel_hist: deque[np.ndarray] = deque(maxlen=SUPERFLUX_LAG)
        self._ref_db = -60.0
        self._decay_per_frame = REF_DECAY_DB_PER_SEC / FPS

        centers = _mel_band_centers(N_MELS, FMIN, FMAX)
        self._mid_idx = [i for i, f in enumerate(centers) if 150.0 <= f <= 2500.0]
        self._high_idx = [i for i, f in enumerate(centers) if f > 2500.0]

    def reset(self) -> None:
        self._audio_buf.fill(0.0)
        self._mel_hist.clear()
        self._ref_db = -60.0

    def process_bands(self, mono_chunk: np.ndarray) -> tuple[float, float, float]:
        """Process one 512-sample mono PCM16 chunk -> (full_flux, mid_flux, high_flux)."""
        samples = np.asarray(mono_chunk, dtype=np.float64).reshape(-1)
        if samples.size != HOP:
            raise ValueError(f"Expected exactly {HOP} mono samples, got {samples.size}")

        self._audio_buf[:-HOP] = self._audio_buf[HOP:]
        self._audio_buf[-HOP:] = samples / 32768.0

        spec = np.fft.rfft(self._audio_buf * self._window)
        power = spec.real * spec.real + spec.imag * spec.imag

        mel_energy = self._mel_fb @ power
        mel_db = 10.0 * np.log10(np.maximum(mel_energy, 1e-12))

        frame_max = float(np.max(mel_db))
        self._ref_db = max(self._ref_db - self._decay_per_frame, frame_max)
        mel_db = np.maximum(mel_db, self._ref_db - TOP_DB)

        if len(self._mel_hist) < SUPERFLUX_LAG:
            self._mel_hist.append(mel_db)
            return 0.0, 0.0, 0.0

        prev = self._mel_hist[0]
        ref = prev.copy()
        ref[1:] = np.maximum(ref[1:], prev[:-1])
        ref[:-1] = np.maximum(ref[:-1], prev[1:])

        diff = np.maximum(0.0, mel_db - ref)
        full_flux = float(np.mean(diff))
        mid_flux = float(np.mean(diff[self._mid_idx])) if self._mid_idx else full_flux
        high_flux = float(np.mean(diff[self._high_idx])) if self._high_idx else full_flux

        self._mel_hist.append(mel_db)
        return full_flux, mid_flux, high_flux

    def process(self, mono_chunk: np.ndarray) -> float:
        """Process one 512-sample mono PCM16 chunk -> full-band SuperFlux (dB/frame)."""
        full_flux, _, _ = self.process_bands(mono_chunk)
        return full_flux


OnsetFeatureExtractor = OnsetStrengthExtractor


def downsample_mono_2x(mono_pcm16: np.ndarray) -> np.ndarray:
    """Convert 44.1 kHz mono PCM16 chunk -> 22.05 kHz float32 in [-1, 1]."""
    arr = np.asarray(mono_pcm16, dtype=np.float32).reshape(-1)
    usable = arr.size - (arr.size % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return (0.5 * (arr[:usable:2] + arr[1:usable:2])) / 32768.0


def prepare_deeprhythm_clip(audio: np.ndarray, sr: int = AUDIO_SR) -> np.ndarray:
    """Prepare a mono float32 clip (>= 8.05 s) for DeepRhythmPredictor."""
    clip = np.asarray(audio, dtype=np.float32).reshape(-1)
    target_len = int(round(DEEPRHYTHM_CLIP_SEC * sr))
    if clip.size == 0:
        return np.zeros(target_len, dtype=np.float32)

    if clip.size > target_len:
        clip = clip[-target_len:].copy()
    else:
        clip = clip.copy()

    clip -= float(np.mean(clip))
    peak = float(np.max(np.abs(clip)))
    if peak > 1e-4:
        clip = clip * (0.90 / peak)

    if clip.size < target_len:
        fade_len = min(int(round(0.05 * sr)), clip.size // 4)
        if fade_len > 1:
            t = np.linspace(0.0, math.pi, fade_len, dtype=np.float32)
            clip[-fade_len:] *= 0.5 * (1.0 + np.cos(t))
        padded = np.zeros(target_len, dtype=np.float32)
        padded[: clip.size] = clip
        return padded
    return clip


def _moving_mean(x: np.ndarray, win: int) -> np.ndarray:
    win = max(3, int(win) | 1)
    pad = win // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(padded, kernel, mode="valid")


def _clean_onset(env: np.ndarray | list[float]) -> np.ndarray:
    x = np.asarray(env, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    x = np.convolve(np.pad(x, (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
    win = max(15, int(round(0.75 * FPS)) | 1)
    return np.maximum(0.0, x - _moving_mean(x, win))


def _overlap_autocorr(o_hp: np.ndarray) -> np.ndarray:
    n = o_hp.size
    if n < 8:
        return np.zeros(max(1, n), dtype=np.float64)
    std = float(np.std(o_hp))
    if std <= 1e-8:
        return np.zeros(n, dtype=np.float64)
    z = (o_hp - float(np.mean(o_hp))) / std
    corr = np.correlate(z, z, mode="full")[n - 1 :]
    energy = z * z
    prefix = np.concatenate(([0.0], np.cumsum(energy)))
    lags_all = np.arange(n, dtype=np.int64)
    left_energy = prefix[n - lags_all]
    right_energy = prefix[n] - prefix[lags_all]
    denom = np.sqrt(np.maximum(left_energy * right_energy, 1e-18))
    ac = np.clip(corr / denom, -1.0, 1.0)
    ac[0] = 1.0
    return ac


def _ac_peak(ac: np.ndarray, target_lag: float) -> float:
    lo = max(2, int(round(target_lag)) - 1)
    hi = min(ac.size // 2, int(round(target_lag)) + 1)
    if lo > hi:
        return 0.0
    return float(np.max(ac[lo : hi + 1]))


def resolve_dance_octave(
    bpm_nn: float | None,
    mid_env: np.ndarray | list[float] | None,
    high_env: np.ndarray | list[float] | None,
    full_env: np.ndarray | list[float] | None = None,
) -> float | None:
    """Resolve half-time pop (80->160) vs double-time ballad (143->71.5) physically.

    Uses microphone-EQ-invariant normalized correlations (no raw amplitude ratios):
      - In 72-86 BPM: doubles to 2*B when full-band SuperFlux has genuine
        percussive beats on every half-beat (e.g. Shake It Off 80 -> 160 BPM).
      - In 132-154 BPM: halves to B/2 ONLY when normalized high-band percussive
        autocorrelation is absent (e.g. piano ballads like drivers license at
        143 -> 71.5 BPM). Never halves >= 155 BPM fast tracks.
    """
    if bpm_nn is None or mid_env is None or high_env is None:
        return bpm_nn

    mid_arr = np.asarray(mid_env, dtype=np.float64).reshape(-1)
    high_arr = np.asarray(high_env, dtype=np.float64).reshape(-1)
    full_arr = (
        np.asarray(full_env, dtype=np.float64).reshape(-1)
        if full_env is not None
        else (0.55 * mid_arr + 0.45 * high_arr)
    )
    n = min(mid_arr.size, high_arr.size, full_arr.size)
    if n < int(FPS * 2.0):
        return bpm_nn

    mid_arr = mid_arr[-n:]
    high_arr = high_arr[-n:]

    mid_hp = _clean_onset(mid_arr)
    high_hp = _clean_onset(high_arr)
    if float(np.mean(mid_hp)) <= 1e-6:
        return bpm_nn

    ac_mid = _overlap_autocorr(mid_hp)
    lag = 60.0 * FPS / float(bpm_nn)

    # Case 1: Half-time fast pop (72-86 BPM -> potential 144-172 BPM).
    # Uses mid-band SuperFlux (150-2500 Hz: kick+snare+clap body, right inside
    # laptop speaker & mic sweet spot, immune to soft >4 kHz hi-hat ticks).
    if 72.0 <= bpm_nn <= 86.0 and lag / 2.0 >= 12.0:
        o_tri = np.convolve(np.pad(mid_hp, (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
        n_phases = max(1, int(round(lag)))
        best_phi = 0
        best_on = -1.0
        for phi in range(n_phases):
            count = int(math.floor((n - 1 - phi) / lag)) + 1
            if count <= 0:
                continue
            idx = np.rint(phi + np.arange(count, dtype=np.float64) * lag).astype(np.int64)
            idx = idx[idx < n]
            if idx.size == 0:
                continue
            avg = float(np.mean(o_tri[idx]))
            if avg > best_on:
                best_on = avg
                best_phi = phi

        mid_start = float(best_phi) + 0.5 * lag
        mid_count = int(math.floor((n - 1 - mid_start) / lag)) + 1
        if mid_count > 0:
            mid_idx = np.rint(mid_start + np.arange(mid_count, dtype=np.float64) * lag).astype(np.int64)
            mid_idx = mid_idx[mid_idx < n]
            e_mid = float(np.mean(o_tri[mid_idx])) if mid_idx.size > 0 else 0.0
        else:
            e_mid = 0.0

        mid_ratio = e_mid / max(best_on, 1e-9)
        ac_base = _ac_peak(ac_mid, lag)
        ac_double = _ac_peak(ac_mid, lag / 2.0)
        if mid_ratio >= 0.25 and ac_double >= 0.16 and ac_double >= 0.42 * max(ac_base, 0.05):
            return float(bpm_nn) * 2.0
        return float(bpm_nn)

    # Case 2: Double-time slow ballad (132-154 BPM -> potential 66-77 BPM).
    # Uses only normalized high-band correlation (EQ-invariant) and never halves >= 155 BPM.
    if 132.0 <= bpm_nn <= 154.0 and 2.0 * lag < n * 0.60:
        ac_high = _overlap_autocorr(high_hp)
        ac_high_b = _ac_peak(ac_high, lag)
        if ac_high_b < 0.16:
            return float(bpm_nn) / 2.0
        return float(bpm_nn)

    return float(bpm_nn)


class TempoPredictor:
    """Unified tempo predictor: DeepRhythm CNN + percussive octave referee (with NumPy fallback)."""

    def __init__(self, prefer_neural: bool = True) -> None:
        self._neural_model = None
        self.backend = "numpy-mir"

        if prefer_neural:
            try:
                from deeprhythm import DeepRhythmPredictor  # type: ignore

                try:
                    self._neural_model = DeepRhythmPredictor(device="cpu")
                except TypeError:
                    self._neural_model = DeepRhythmPredictor()
                self.backend = "deeprhythm"
            except Exception as exc:
                self._neural_model = None
                self.backend = "numpy-mir"
                print(
                    f"[beat2] DeepRhythm not available ({exc}); falling back to NumPy MIR.",
                    flush=True,
                )

    @property
    def is_neural(self) -> bool:
        return self._neural_model is not None

    def estimate(
        self,
        audio_22k: np.ndarray | None = None,
        onset_env: np.ndarray | list[float] | None = None,
        mid_env: np.ndarray | list[float] | None = None,
        high_env: np.ndarray | list[float] | None = None,
        sr: int = AUDIO_SR,
    ) -> tuple[float | None, float]:
        """Return (bpm, confidence in [0..1]) using the active backend."""
        if self._neural_model is not None and audio_22k is not None:
            arr = np.asarray(audio_22k, dtype=np.float32).reshape(-1)
            if arr.size < int(round(MIN_AUDIO_SEC * sr)):
                return None, 0.0
            clip = prepare_deeprhythm_clip(arr, sr=sr)
            try:
                result = self._neural_model.predict_from_audio(
                    clip, sr, include_confidence=True
                )
                if isinstance(result, (tuple, list)) and len(result) >= 2:
                    raw_bpm, raw_conf = result[0], result[1]
                else:
                    raw_bpm, raw_conf = result, 0.80
                bpm_val = float(np.asarray(raw_bpm).reshape(-1)[0])
                conf_val = float(np.asarray(raw_conf).reshape(-1)[0])
                if not math.isfinite(bpm_val) or bpm_val <= 0.0:
                    return None, 0.0
                if not math.isfinite(conf_val):
                    conf_val = 0.0
                resolved = resolve_dance_octave(bpm_val, mid_env, high_env, full_env=onset_env)
                return resolved, float(np.clip(conf_val, 0.0, 1.0))
            except Exception:
                pass

        if onset_env is not None:
            return estimate_bpm(onset_env)
        return None, 0.0


def _parabolic_shift(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= arr.size - 1:
        return 0.0
    a = float(arr[idx - 1])
    b = float(arr[idx])
    c = float(arr[idx + 1])
    curvature = a - 2.0 * b + c
    if abs(curvature) <= 1e-12:
        return 0.0
    shift = 0.5 * (a - c) / curvature
    return float(np.clip(shift, -0.5, 0.5))


def _estimate_bpm_details(
    env: np.ndarray | list[float],
    prev_bpm: float | None = None,
) -> tuple[float | None, float, list[tuple[float, float, float]]]:
    """Fallback pure-NumPy MIR estimator (Percival/Tzanetakis + Ellis prior)."""
    _ = prev_bpm
    x = np.asarray(env, dtype=np.float64).reshape(-1)
    n = x.size
    if n < int(FPS * MIN_WINDOW_SEC):
        return None, 0.0, []

    o_hp = _clean_onset(x)
    std_hp = float(np.std(o_hp))
    if std_hp <= 1e-8:
        return None, 0.0, []
    z = (o_hp - float(np.mean(o_hp))) / std_hp
    ac = _overlap_autocorr(o_hp)

    min_lag = max(2, int(math.floor(FPS * 60.0 / MAX_BPM)))
    max_lag = min(int(math.ceil(FPS * 60.0 / MIN_BPM)), n // 2 - 1)
    if max_lag <= min_lag:
        return None, 0.0, []

    max_harm_lag = int(0.65 * n)
    enh = np.zeros(max_lag + 1, dtype=np.float64)
    for lag in range(min_lag, max_lag + 1):
        val = max(0.0, float(ac[lag]))
        wsum = 1.0
        if 2 * lag <= max_harm_lag:
            val += 0.5 * max(0.0, float(ac[2 * lag]))
            wsum += 0.5
        if 4 * lag <= max_harm_lag:
            val += 0.25 * max(0.0, float(ac[4 * lag]))
            wsum += 0.25
        enh[lag] = val / wsum

    peaks: list[tuple[float, int]] = []
    for lag in range(min_lag, max_lag + 1):
        left = enh[lag - 1] if lag > min_lag else -1.0
        right = enh[lag + 1] if lag < max_lag else -1.0
        if enh[lag] >= left and enh[lag] >= right and enh[lag] > 0.02:
            peaks.append((float(enh[lag]), lag))
    peaks.sort(reverse=True)

    cand_lags: list[int] = []
    for _, lag in peaks:
        if all(abs(lag - existing) > 2 for existing in cand_lags):
            cand_lags.append(lag)
        if len(cand_lags) >= 8:
            break

    extra: list[int] = []
    for lag in cand_lags[:4]:
        for target in (lag * 2, int(round(lag / 2.0))):
            if min_lag <= target <= max_lag:
                lo = max(min_lag, target - 1)
                hi = min(max_lag, target + 1)
                best_t = lo + int(np.argmax(ac[lo : hi + 1]))
                if ac[best_t] > 0.04 and all(abs(best_t - c) > 1 for c in cand_lags + extra):
                    extra.append(best_t)
    cand_lags.extend(extra)

    if not cand_lags:
        best_l = min_lag + int(np.argmax(enh[min_lag : max_lag + 1]))
        cand_lags = [best_l]

    o_tri = np.convolve(np.pad(z, (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
    o_tri_std = float(np.std(o_tri))
    if o_tri_std > 1e-12:
        o_tri = (o_tri - float(np.mean(o_tri))) / o_tri_std

    scored: list[tuple[float, float, float, int]] = []
    for lag in cand_lags:
        shift = _parabolic_shift(ac, lag)
        lag_ref = lag + shift
        bpm = 60.0 * FPS / lag_ref

        n_phases = max(1, int(round(lag_ref)))
        best_pulse = 0.0
        for phi in range(n_phases):
            count = int(math.floor((n - 1 - phi) / lag_ref)) + 1
            if count <= 0:
                continue
            indices = np.rint(phi + np.arange(count, dtype=np.float64) * lag_ref).astype(np.int64)
            indices = indices[indices < n]
            if indices.size == 0:
                continue
            proj = float(np.sum(o_tri[indices])) / math.sqrt(float(indices.size))
            if proj > best_pulse:
                best_pulse = proj

        prior = math.exp(
            -0.5 * (math.log2(bpm / PRIOR_CENTER_BPM) / PRIOR_SIGMA_OCTAVES) ** 2
        )
        ac_pos = max(0.0, float(ac[lag]))
        periodicity = 0.55 * ac_pos + 0.45 * float(enh[lag])
        score = periodicity * best_pulse * prior
        scored.append((score, bpm, ac_pos, lag))

    scored.sort(reverse=True)
    _, best_bpm, best_conf, _ = scored[0]
    candidates = [(bpm, conf, sc) for sc, bpm, conf, _ in scored[:6]]
    return float(best_bpm), float(np.clip(best_conf, 0.0, 1.0)), candidates


def estimate_bpm(
    env: np.ndarray | list[float],
    prev_bpm: float | None = None,
) -> tuple[float | None, float]:
    """Estimate tempo (BPM) and confidence [0..1] from a SuperFlux onset envelope."""
    bpm, confidence, _ = _estimate_bpm_details(env, prev_bpm=prev_bpm)
    return bpm, confidence


def resolve_microphone_source(requested: str | None = None) -> str:
    """Resolve and validate a PulseAudio microphone input, rejecting `.monitor`."""
    try:
        listed = subprocess.run(
            ["pactl", "list", "short", "sources"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Unable to query PulseAudio sources via pactl. Verify PulseAudio is running."
        ) from exc

    available = []
    for line in listed.splitlines():
        fields = line.split()
        if len(fields) >= 2:
            available.append(fields[1])

    if requested:
        source = requested.strip()
    else:
        try:
            source = subprocess.run(
                ["pactl", "get-default-source"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "Unable to get default PulseAudio source. Pass --mic-source explicitly."
            ) from exc

    if not source or source not in available:
        raise ValueError(
            f"Microphone source '{source}' not found. Available: {', '.join(available) or '(none)'}"
        )
    if "monitor" in source.lower():
        raise ValueError(
            f"Source '{source}' is a monitor/loopback source, not a physical microphone. "
            "Select an input microphone source with --mic-source."
        )
    return source


def _pcm_to_mono(raw: bytes, channels: int) -> np.ndarray:
    values = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    usable = values.size - (values.size % channels)
    values = values[:usable]
    if channels == 1:
        return values
    return values.reshape(-1, channels).mean(axis=1)


def _live_chunks(proc: subprocess.Popen, channels: int):
    chunk_bytes = HOP * channels * 2
    while True:
        raw = proc.stdout.read(chunk_bytes) if proc.stdout else b""
        if not raw or len(raw) < chunk_bytes:
            return
        yield raw


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live BPM tracker (DeepRhythm CNN + percussive octave referee)"
    )
    parser.add_argument("--wav", help="Analyze an uncompressed 44.1 kHz 16-bit PCM WAV file")
    parser.add_argument("--mic-source", help="Explicit PulseAudio microphone source (not .monitor)")
    parser.add_argument("--no-neural", action="store_true", help="Force pure-NumPy MIR fallback")
    args = parser.parse_args()

    predictor = TempoPredictor(prefer_neural=not args.no_neural)
    print(f"[beat2] Active BPM backend: {predictor.backend}", flush=True)

    max_chunks_22k = int(math.ceil(DEEPRHYTHM_CLIP_SEC * AUDIO_SR / HOP_22K)) + 2
    env_max = int(round(WINDOW_SEC * FPS))

    if args.wav:
        extractor = OnsetStrengthExtractor()
        env_full: deque[float] = deque(maxlen=env_max)
        env_mid: deque[float] = deque(maxlen=env_max)
        env_high: deque[float] = deque(maxlen=env_max)
        audio_chunks: deque[np.ndarray] = deque(maxlen=max_chunks_22k)
        try:
            with wave.open(args.wav, "rb") as wav:
                rate = wav.getframerate()
                channels = wav.getnchannels()
                width = wav.getsampwidth()
                if rate != RATE or width != 2 or channels not in (1, 2) or wav.getcomptype() != "NONE":
                    raise ValueError(
                        f"Expected 44.1 kHz 16-bit PCM mono/stereo WAV, got "
                        f"{rate} Hz, {channels} ch, {width * 8}-bit"
                    )
                chunks_read = 0
                next_report = int(round(FPS * 2.5))
                while True:
                    raw = wav.readframes(HOP)
                    if len(raw) < HOP * channels * 2:
                        break
                    mono = _pcm_to_mono(raw, channels)
                    ff, mf, hf = extractor.process_bands(mono)
                    env_full.append(ff)
                    env_mid.append(mf)
                    env_high.append(hf)
                    audio_chunks.append(downsample_mono_2x(mono))
                    chunks_read += 1
                    if chunks_read >= next_report:
                        audio_22k = np.concatenate(list(audio_chunks))
                        bpm, conf = predictor.estimate(
                            audio_22k=audio_22k,
                            onset_env=list(env_full),
                            mid_env=list(env_mid),
                            high_env=list(env_high),
                        )
                        print(
                            f"t={chunks_read / FPS:5.1f}s BPM={bpm if bpm else 0:6.1f} "
                            f"conf={conf:.2f} [{predictor.backend}]",
                            flush=True,
                        )
                        next_report += max(1, int(round(FPS * 1.0)))
        except (OSError, ValueError) as exc:
            print(f"WAV analysis failed: {exc}", file=sys.stderr)
            return 2
        return 0

    try:
        mic_source = resolve_microphone_source(args.mic_source)
    except (RuntimeError, ValueError) as exc:
        print(f"Microphone source error: {exc}", file=sys.stderr)
        return 2

    proc = subprocess.Popen(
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
    print(f"Listening via room mic ({mic_source})... Ctrl+C to stop.", flush=True)
    extractor = OnsetStrengthExtractor()
    env_full_live: deque[float] = deque(maxlen=env_max)
    env_mid_live: deque[float] = deque(maxlen=env_max)
    env_high_live: deque[float] = deque(maxlen=env_max)
    audio_live: deque[np.ndarray] = deque(maxlen=max_chunks_22k)
    start = time.time()
    last_report = 0.0
    try:
        for raw in _live_chunks(proc, CHANNELS):
            mono = _pcm_to_mono(raw, CHANNELS)
            if mono.size != HOP:
                continue
            ff, mf, hf = extractor.process_bands(mono)
            env_full_live.append(ff)
            env_mid_live.append(mf)
            env_high_live.append(hf)
            audio_live.append(downsample_mono_2x(mono))
            now = time.time() - start
            if now - last_report >= 0.8 and len(audio_live) * HOP_22K >= int(MIN_AUDIO_SEC * AUDIO_SR):
                last_report = now
                audio_22k = np.concatenate(list(audio_live))
                bpm, conf = predictor.estimate(
                    audio_22k=audio_22k,
                    onset_env=list(env_full_live),
                    mid_env=list(env_mid_live),
                    high_env=list(env_high_live),
                )
                if bpm is None:
                    print(f"[{now:5.1f}s] no beat yet (conf={conf:.2f})", flush=True)
                else:
                    print(
                        f"[{now:5.1f}s] BPM={bpm:6.1f} conf={conf:.2f} [{predictor.backend}]",
                        flush=True,
                    )
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("Stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
