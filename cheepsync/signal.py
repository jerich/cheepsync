"""
Core signal generation and analysis for cheepsync.

All functions are pure (numpy arrays in, numpy arrays out) with no I/O,
making them independently testable without audio hardware or video files.

Marker signal structure (one shot per button press):
    [30ms sync pulse @ base_freq]
    [5ms silence]
    [8 FSK bits × 20ms each: base_freq=0, base_freq+fsk_shift=1]
    = ~195ms total

The 8-bit marker ID allows 256 unique markers per session.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import numpy.typing as npt
from scipy import signal as sp_signal

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_BASE_FREQ: float = 18_000.0   # Hz
DEFAULT_FSK_SHIFT: float = 500.0      # Hz — keeps total bandwidth ≤500 Hz
DEFAULT_SAMPLE_RATE: int = 48_000     # Hz

# Marker timing constants (seconds)
_SYNC_PULSE_DUR = 0.030   # 30 ms
_GAP_DUR = 0.005          # 5 ms
_BIT_DUR = 0.020          # 20 ms per FSK bit
_NUM_BITS = 8
_FADE_DUR = 0.005         # 5 ms cosine fade-in/out

# Total marker duration
MARKER_DURATION = _SYNC_PULSE_DUR + _GAP_DUR + _NUM_BITS * _BIT_DUR  # 0.195 s

# Minimum time between two markers (refractory period for detection)
MIN_MARKER_SPACING = 0.5  # seconds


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
    """Return a float32 mono sine tone with cosine fade-in/out.

    The cosine fade ramps from 0 to full amplitude over `fade_ms` milliseconds
    at both the start and end, eliminating audible clicks when tones are
    concatenated.
    """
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
    """Build one FSK marker burst as a float32 mono array (~195ms).

    Layout:
        sync_pulse (30ms) | gap (5ms) | bit_0 (20ms) | ... | bit_7 (20ms)

    marker_id must be in [0, 255]. Bits are emitted MSB-first.
    """
    if not (0 <= marker_id <= 0xFF):
        raise ValueError(f"marker_id must be 0–255, got {marker_id}")

    segments: list[npt.NDArray[np.float32]] = []

    # Sync pulse
    segments.append(make_tone(base_freq, _SYNC_PULSE_DUR, sample_rate, amplitude))

    # Gap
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

def bandpass_filter(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> npt.NDArray[np.float32]:
    """Butterworth bandpass via second-order sections (numerically stable near Nyquist).

    SOS form is mandatory here: at 48kHz, 18–20kHz sits at 0.75–0.833 of Nyquist,
    where the standard ba-form transfer function is numerically ill-conditioned.
    """
    nyq = sample_rate / 2.0
    low = low_hz / nyq
    high = min(high_hz / nyq, 0.999)
    sos = sp_signal.butter(order, [low, high], btype="band", output="sos")
    filtered = sp_signal.sosfilt(sos, audio.astype(np.float64))
    return filtered.astype(np.float32)


def compute_envelope(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    window_ms: float = 5.0,
) -> npt.NDArray[np.float32]:
    """RMS energy envelope in non-overlapping windows.

    Returns a 1-D array where each sample is the RMS of one `window_ms` chunk.
    The last incomplete window is zero-padded before computing RMS.
    Default window reduced to 5ms (was 10ms) to match the shorter marker signal.
    """
    window_n = max(1, int(window_ms * 1e-3 * sample_rate))
    pad = (-len(audio)) % window_n
    padded = np.concatenate([audio, np.zeros(pad, dtype=np.float32)]) if pad else audio
    frames = padded.reshape(-1, window_n)
    return np.sqrt(np.mean(frames ** 2, axis=1)).astype(np.float32)


def find_marker_onsets(
    envelope: npt.NDArray[np.float32],
    window_ms: float = 5.0,
    threshold_factor: float = 5.0,
    min_spacing_sec: float = MIN_MARKER_SPACING,
) -> list[int]:
    """Detect marker onset indices in an RMS envelope array.

    Each returned index is in envelope-sample units (multiply by window_ms/1000
    to get seconds). The refractory period after each detection is
    `min_spacing_sec`, preventing double-triggers on the same marker.

    Threshold = median(lowest 50% of envelope values) × threshold_factor.
    """
    if len(envelope) == 0:
        return []

    sorted_env = np.sort(envelope)
    noise_floor = float(np.median(sorted_env[: len(sorted_env) // 2]))
    threshold = noise_floor * threshold_factor

    window_sec = window_ms * 1e-3
    refractory_samples = int(min_spacing_sec / window_sec)

    onsets: list[int] = []
    i = 0
    while i < len(envelope):
        if envelope[i] > threshold:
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
    """Decode the 8-bit FSK marker ID from a detected onset.

    `onset_sample` is the sample index of the sync pulse onset.
    Skips the 30ms sync pulse + 5ms gap, then reads 8 FSK bits of 20ms each.

    Returns the decoded integer (0–255), or None if the bit windows extend
    past the end of the audio array (truncated recording).

    FFT bin resolution at 48kHz / 1024 samples ≈ 47 Hz.
    500 Hz FSK shift = ~10 bins apart — clearly distinguishable.
    """
    skip_n = int((_SYNC_PULSE_DUR + _GAP_DUR) * sample_rate)
    bit_n = int(_BIT_DUR * sample_rate)
    data_start = onset_sample + skip_n

    bits: list[int] = []
    for i in range(_NUM_BITS):
        seg_start = data_start + i * bit_n
        seg_end = seg_start + bit_n
        if seg_end > len(audio):
            return None  # truncated

        frame = audio[seg_start:seg_end].astype(np.float64)
        frame *= np.hanning(len(frame))

        fft_n = 1
        while fft_n < len(frame):
            fft_n <<= 1
        spectrum = np.abs(np.fft.rfft(frame, n=fft_n))
        freqs = np.fft.rfftfreq(fft_n, d=1.0 / sample_rate)

        bin0 = int(np.argmin(np.abs(freqs - base_freq)))
        bin1 = int(np.argmin(np.abs(freqs - (base_freq + fsk_shift))))

        bits.append(1 if spectrum[bin1] > spectrum[bin0] else 0)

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
    threshold_factor: float = 5.0,
    window_ms: float = 5.0,
) -> list[tuple[float, int]]:
    """Detect and decode all FSK markers in an audio array.

    Pipeline:
        1. Bandpass filter around the two FSK tones
        2. Compute RMS envelope
        3. Find marker onsets
        4. Decode 8-bit ID from each onset
        5. Deduplicate: if the same marker_id appears more than once,
           keep the first occurrence and warn about the duplicate

    Returns a list of (absolute_time_seconds, marker_id) pairs, sorted by time.
    """
    low_hz = max(1.0, base_freq - 300.0)
    high_hz = base_freq + fsk_shift + 300.0
    filtered = bandpass_filter(audio, sample_rate, low_hz, high_hz)

    envelope = compute_envelope(filtered, sample_rate, window_ms)

    onset_env_indices = find_marker_onsets(
        envelope,
        window_ms=window_ms,
        threshold_factor=threshold_factor,
    )

    window_n = max(1, int(window_ms * 1e-3 * sample_rate))
    onset_audio_samples = [idx * window_n for idx in onset_env_indices]

    raw: list[tuple[float, int]] = []
    for onset in onset_audio_samples:
        marker_id = decode_marker(audio, onset, sample_rate, base_freq, fsk_shift)
        if marker_id is None:
            continue
        time_sec = onset / sample_rate
        raw.append((time_sec, marker_id))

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
                f"(first seen at t={seen[marker_id]:.3f}s) — discarding duplicate",
                stacklevel=2,
            )
        else:
            seen[marker_id] = time_sec
            validated.append((time_sec, marker_id))

    return validated
