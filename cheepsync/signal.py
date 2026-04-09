"""
Core signal generation and analysis for cheepsync.

All functions are pure (numpy arrays in, numpy arrays out) with no I/O,
making them independently testable without audio hardware or video files.

Marker signal structure (one shot per button press):
    [30ms sync pulse @ base_freq]
    [10ms silence gap]
    [8 FSK bits × 20ms each: base_freq=0, base_freq+fsk_shift=1]
    = 200ms total

The 8-bit marker ID allows 256 unique markers per session.

Detection: Goertzel filter at base_freq for onset detection (single-bin DFT,
no broadband pre-filter needed), Goertzel-based FSK decode at each onset.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import numpy.typing as npt

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_BASE_FREQ: float = 18_000.0   # Hz
DEFAULT_FSK_SHIFT: float = 500.0      # Hz
DEFAULT_SAMPLE_RATE: int = 48_000     # Hz

# Marker timing constants (seconds)
_SYNC_PULSE_DUR = 0.030   # 30 ms
_GAP_DUR = 0.010          # 10 ms
_BIT_DUR = 0.020          # 20 ms per FSK bit
_NUM_BITS = 8

# Total marker duration: 30 + 10 + 8×20 = 200ms
MARKER_DURATION = _SYNC_PULSE_DUR + _GAP_DUR + _NUM_BITS * _BIT_DUR  # 0.200 s

# Minimum spacing between detected markers (200ms marker + 50ms guard).
MIN_MARKER_SPACING = 0.25   # seconds


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def make_tone(
    freq: float,
    duration: float,
    sample_rate: int,
    amplitude: float = 0.8,
    fade_ms: float = 5.0,
) -> npt.NDArray[np.float32]:
    """Return a float32 mono sine tone with cosine fade-in/out."""
    n = int(duration * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    out = (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    fade_n = min(int(fade_ms * 1e-3 * sample_rate), n // 2)
    if fade_n > 0:
        ramp = (0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))).astype(np.float32)
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]

    return out


def encode_marker(
    marker_id: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    base_freq: float = DEFAULT_BASE_FREQ,
    fsk_shift: float = DEFAULT_FSK_SHIFT,
    amplitude: float = 0.8,
) -> npt.NDArray[np.float32]:
    """Build one FSK marker burst as a float32 mono array (200ms).

    Layout:
        sync_pulse (30ms) | gap (10ms) | bit_0 (20ms) | ... | bit_7 (20ms)

    marker_id must be in [0, 255]. Bits are emitted MSB-first.
    """
    if not (0 <= marker_id <= 0xFF):
        raise ValueError(f"marker_id must be 0–255, got {marker_id}")

    segments: list[npt.NDArray[np.float32]] = []

    # Sync pulse
    segments.append(make_tone(base_freq, _SYNC_PULSE_DUR, sample_rate, amplitude))

    # Silence gap
    gap_n = int(_GAP_DUR * sample_rate)
    segments.append(np.zeros(gap_n, dtype=np.float32))

    # 8 FSK bits, MSB first
    for bit_index in range(_NUM_BITS - 1, -1, -1):
        bit = (marker_id >> bit_index) & 1
        freq = base_freq + (fsk_shift if bit else 0.0)
        segments.append(make_tone(freq, _BIT_DUR, sample_rate, amplitude))

    return np.concatenate(segments)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def goertzel_power(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    freq: float,
    window_n: int,
) -> npt.NDArray[np.float64]:
    """Goertzel magnitude-squared at *freq* in non-overlapping windows.

    Equivalent to computing a single DFT bin per window, but O(N) per
    frequency instead of O(N log N) for a full FFT.  All windows are
    evaluated in parallel via numpy broadcasting.

    Returns a 1-D float64 array with one power value per window.
    """
    pad = (-len(audio)) % window_n
    padded = np.concatenate([audio, np.zeros(pad, dtype=np.float32)]) if pad else audio
    frames = padded.reshape(-1, window_n).astype(np.float64)

    k = round(window_n * freq / sample_rate)
    w = 2.0 * np.pi * k / window_n
    coeff = 2.0 * np.cos(w)

    s1 = np.zeros(frames.shape[0], dtype=np.float64)
    s2 = np.zeros(frames.shape[0], dtype=np.float64)
    for n in range(window_n):
        s0 = frames[:, n] + coeff * s1 - s2
        s2 = s1
        s1 = s0

    return s1 * s1 + s2 * s2 - coeff * s1 * s2


def _goertzel_mag(
    frame: npt.NDArray,
    sample_rate: int,
    freq: float,
) -> float:
    """Goertzel magnitude-squared at *freq* for a single frame."""
    N = len(frame)
    k = round(N * freq / sample_rate)
    w = 2.0 * np.pi * k / N
    coeff = 2.0 * np.cos(w)

    s1 = 0.0
    s2 = 0.0
    for x in frame:
        s0 = float(x) + coeff * s1 - s2
        s2 = s1
        s1 = s0

    return s1 * s1 + s2 * s2 - coeff * s1 * s2


def find_marker_onsets(
    tone_mag: npt.NDArray[np.float64],
    window_ms: float = 5.0,
    threshold_factor: float = 10.0,
    min_spacing_sec: float = MIN_MARKER_SPACING,
) -> list[int]:
    """Detect marker onsets in a Goertzel magnitude timeseries.

    Threshold = median(lower 50% of tone_mag) × threshold_factor.
    Default factor is 10 — higher than for broadband RMS because a single
    DFT bin's noise follows a Rayleigh distribution (wider tail than RMS).

    After each detection, skip min_spacing_sec (refractory period).

    Returns onset indices in window-sample units.
    """
    if len(tone_mag) == 0:
        return []

    sorted_mag = np.sort(tone_mag)
    noise_floor = float(np.median(sorted_mag[: max(1, len(sorted_mag) // 2)]))
    threshold = noise_floor * threshold_factor

    window_sec = window_ms * 1e-3
    refractory_samples = int(min_spacing_sec / window_sec)

    onsets: list[int] = []
    i = 0
    while i < len(tone_mag):
        if tone_mag[i] > threshold:
            onsets.append(i)
            i += refractory_samples
        else:
            i += 1

    return onsets


def decode_marker(
    audio: npt.NDArray[np.float32],
    onset_sample: int,
    sample_rate: int,
    base_freq: float = DEFAULT_BASE_FREQ,
    fsk_shift: float = DEFAULT_FSK_SHIFT,
) -> Optional[int]:
    """Decode the 8-bit FSK marker ID from an onset position.

    Skips the 30ms sync pulse + 10ms gap, then reads 8 FSK bits of 20ms each.
    Each bit is decoded by comparing Goertzel magnitude at base_freq vs
    base_freq + fsk_shift.
    Returns the decoded integer (0–255), or None if the recording is truncated.
    """
    skip_n = int((_SYNC_PULSE_DUR + _GAP_DUR) * sample_rate)
    bit_n = int(_BIT_DUR * sample_rate)
    data_start = onset_sample + skip_n
    freq_1 = base_freq + fsk_shift

    bits: list[int] = []
    for i in range(_NUM_BITS):
        seg_start = data_start + i * bit_n
        seg_end = seg_start + bit_n
        if seg_end > len(audio):
            return None

        frame = audio[seg_start:seg_end].astype(np.float64)
        p0 = _goertzel_mag(frame, sample_rate, base_freq)
        p1 = _goertzel_mag(frame, sample_rate, freq_1)
        bits.append(1 if p1 > p0 else 0)

    result = 0
    for b in bits:
        result = (result << 1) | b
    return result


# ---------------------------------------------------------------------------
# Full analysis pipeline
# ---------------------------------------------------------------------------

def analyze_audio(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    base_freq: float = DEFAULT_BASE_FREQ,
    fsk_shift: float = DEFAULT_FSK_SHIFT,
    threshold_factor: float = 10.0,
    window_ms: float = 5.0,
    debug: bool = False,
) -> list[tuple[float, int]]:
    """Detect and decode all FSK markers in an audio array.

    Pipeline:
        1. Goertzel filter at base_freq in non-overlapping windows (no
           broadband pre-filter needed — Goertzel selects a single bin)
        2. Threshold onset detection on Goertzel magnitude
        3. Decode 8-bit ID from each onset via Goertzel at both FSK freqs
        4. Deduplicate: keep first occurrence of each marker_id

    Returns list of (absolute_time_seconds, marker_id) sorted by time.
    """
    # Goertzel inherently selects a single frequency bin — no broadband
    # pre-filtering needed.  Running on raw audio preserves the ambient noise
    # floor at base_freq, giving the median-based threshold a meaningful
    # baseline (a highpass would zero out most noise, collapsing the floor).
    window_n = max(1, int(window_ms * 1e-3 * sample_rate))
    tone_power = goertzel_power(audio, sample_rate, base_freq, window_n)
    # Use magnitude (sqrt of power) — Rayleigh-distributed, tighter tails
    # than chi-squared power, so threshold_factor works more predictably.
    tone_mag = np.sqrt(tone_power)

    onset_env_indices = find_marker_onsets(
        tone_mag,
        window_ms=window_ms,
        threshold_factor=threshold_factor,
    )

    if debug:
        sorted_mag = np.sort(tone_mag)
        nf = float(np.median(sorted_mag[: max(1, len(sorted_mag) // 2)]))
        print(f"    noise_floor={nf:.4f}  threshold={nf * threshold_factor:.4f}  "
              f"candidates={len(onset_env_indices)}")

    onset_audio_samples = [idx * window_n for idx in onset_env_indices]

    raw: list[tuple[float, int]] = []
    for onset in onset_audio_samples:
        t = onset / sample_rate
        marker_id = decode_marker(audio, onset, sample_rate, base_freq, fsk_shift)
        if marker_id is None:
            if debug:
                print(f"    onset t={t:.3f}s → truncated")
            continue
        if debug:
            print(f"    onset t={t:.3f}s → marker {marker_id}")
        raw.append((t, marker_id))

    if not raw:
        return []

    raw.sort(key=lambda x: x[0])

    # Deduplicate: keep first occurrence of each marker_id
    seen: dict[int, float] = {}
    validated: list[tuple[float, int]] = []
    for time_sec, marker_id in raw:
        if marker_id in seen:
            warnings.warn(
                f"Duplicate detection of marker {marker_id} at t={time_sec:.3f}s "
                f"(first seen at t={seen[marker_id]:.3f}s) — discarding",
                stacklevel=2,
            )
        else:
            seen[marker_id] = time_sec
            validated.append((time_sec, marker_id))

    return validated
