"""
Core signal generation and analysis for cheepsync.

All functions are pure (numpy arrays in, numpy arrays out) with no I/O,
making them independently testable without audio hardware or video files.

Signal structure (one burst every `burst_interval` seconds):
    [50ms sync pulse @ base_freq]
    [10ms silence]
    [16 FSK bits × 40ms each: base_freq=0, base_freq+fsk_shift=1]
    [silence to fill remainder of burst_interval]

The 16-bit burst counter allows ~36 hours of unique IDs at 2s intervals.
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
DEFAULT_BURST_INTERVAL: float = 2.0   # seconds
DEFAULT_SAMPLE_RATE: int = 48_000     # Hz

# Burst timing constants (seconds)
_SYNC_PULSE_DUR = 0.050   # 50 ms
_GAP_DUR = 0.010          # 10 ms
_BIT_DUR = 0.040          # 40 ms per FSK bit
_NUM_BITS = 16
_FADE_DUR = 0.005         # 5 ms cosine fade-in/out

# Derived
_BURST_PAYLOAD_DUR = _SYNC_PULSE_DUR + _GAP_DUR + _NUM_BITS * _BIT_DUR  # 0.700 s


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


def encode_burst(
    burst_id: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    base_freq: float = DEFAULT_BASE_FREQ,
    fsk_shift: float = DEFAULT_FSK_SHIFT,
    burst_interval: float = DEFAULT_BURST_INTERVAL,
    amplitude: float = 0.8,
) -> npt.NDArray[np.float32]:
    """Build one complete FSK burst as a float32 mono array.

    Layout:
        sync_pulse (50ms) | gap (10ms) | bit_0 (40ms) | ... | bit_15 (40ms)
        | trailing_silence (to fill burst_interval)

    burst_id must be in [0, 65535]. Bits are emitted MSB-first.
    The returned array is exactly `int(burst_interval * sample_rate)` samples.
    """
    if not (0 <= burst_id <= 0xFFFF):
        raise ValueError(f"burst_id must be 0–65535, got {burst_id}")

    segments: list[npt.NDArray[np.float32]] = []

    # Sync pulse
    segments.append(make_tone(base_freq, _SYNC_PULSE_DUR, sample_rate, amplitude))

    # Gap
    gap_n = int(_GAP_DUR * sample_rate)
    segments.append(np.zeros(gap_n, dtype=np.float32))

    # 16 FSK bits, MSB first
    for bit_index in range(_NUM_BITS - 1, -1, -1):
        bit = (burst_id >> bit_index) & 1
        freq = base_freq + (fsk_shift if bit else 0.0)
        segments.append(make_tone(freq, _BIT_DUR, sample_rate, amplitude))

    payload = np.concatenate(segments)

    # Pad to exactly burst_interval
    total_n = int(burst_interval * sample_rate)
    if len(payload) > total_n:
        payload = payload[:total_n]
    elif len(payload) < total_n:
        payload = np.concatenate([payload, np.zeros(total_n - len(payload), dtype=np.float32)])

    return payload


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
    window_ms: float = 10.0,
) -> npt.NDArray[np.float32]:
    """RMS energy envelope in non-overlapping windows.

    Returns a 1-D array where each sample is the RMS of one `window_ms` chunk.
    The last incomplete window is zero-padded before computing RMS.
    """
    window_n = max(1, int(window_ms * 1e-3 * sample_rate))
    # Zero-pad to a multiple of window_n
    pad = (-len(audio)) % window_n
    padded = np.concatenate([audio, np.zeros(pad, dtype=np.float32)]) if pad else audio
    frames = padded.reshape(-1, window_n)
    return np.sqrt(np.mean(frames ** 2, axis=1)).astype(np.float32)


def find_burst_onsets(
    envelope: npt.NDArray[np.float32],
    window_ms: float = 10.0,
    threshold_factor: float = 5.0,
    burst_interval: float = DEFAULT_BURST_INTERVAL,
) -> list[int]:
    """Detect burst onset indices in an RMS envelope array.

    Each returned index is in envelope-sample units (multiply by window_ms/1000
    to get seconds). The refractory period after each detection is
    `burst_interval * 0.8` seconds, preventing double-triggers on the same burst.

    Threshold = median(lowest 50% of envelope values) × threshold_factor.
    Using the lower half of the distribution gives a robust noise floor estimate
    even when bursts occupy up to 35% of the timeline.
    """
    if len(envelope) == 0:
        return []

    # Robust noise floor: median of the quieter half
    sorted_env = np.sort(envelope)
    noise_floor = float(np.median(sorted_env[: len(sorted_env) // 2]))
    threshold = noise_floor * threshold_factor

    window_sec = window_ms * 1e-3
    refractory_samples = int(burst_interval * 0.8 / window_sec)

    onsets: list[int] = []
    i = 0
    while i < len(envelope):
        if envelope[i] > threshold:
            onsets.append(i)
            i += refractory_samples
        else:
            i += 1

    return onsets


def decode_burst(
    audio: npt.NDArray[np.float32],
    onset_sample: int,
    sample_rate: int,
    base_freq: float = DEFAULT_BASE_FREQ,
    fsk_shift: float = DEFAULT_FSK_SHIFT,
) -> Optional[int]:
    """Decode the 16-bit FSK counter from a burst.

    `onset_sample` is the sample index (in `audio`) of the sync pulse onset.
    Skips the 50ms sync pulse + 10ms gap, then reads 16 FSK bits of 40ms each.

    Returns the decoded integer (0–65535), or None if the bit windows extend
    past the end of the audio array (partial burst at recording boundary).

    Each bit is decoded by comparing FFT magnitude at base_freq vs
    base_freq+fsk_shift within a Hann-windowed 40ms frame. With 48kHz/1920
    samples, FFT bin resolution is 25 Hz — the 500 Hz FSK shift spans 20 bins,
    giving reliable discrimination even in compressed audio.
    """
    # Advance past sync pulse + gap
    skip_n = int((_SYNC_PULSE_DUR + _GAP_DUR) * sample_rate)
    bit_n = int(_BIT_DUR * sample_rate)
    data_start = onset_sample + skip_n

    bits: list[int] = []
    for i in range(_NUM_BITS):
        seg_start = data_start + i * bit_n
        seg_end = seg_start + bit_n
        if seg_end > len(audio):
            return None  # partial burst

        frame = audio[seg_start:seg_end].astype(np.float64)
        frame *= np.hanning(len(frame))

        # Zero-pad to next power of 2 for FFT speed
        fft_n = 1
        while fft_n < len(frame):
            fft_n <<= 1
        spectrum = np.abs(np.fft.rfft(frame, n=fft_n))
        freqs = np.fft.rfftfreq(fft_n, d=1.0 / sample_rate)

        # Find nearest bin to each FSK frequency
        bin0 = int(np.argmin(np.abs(freqs - base_freq)))
        bin1 = int(np.argmin(np.abs(freqs - (base_freq + fsk_shift))))

        bits.append(1 if spectrum[bin1] > spectrum[bin0] else 0)

    # Reconstruct integer MSB-first
    result = 0
    for b in bits:
        result = (result << 1) | b
    return result


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def analyze_audio(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    base_freq: float = DEFAULT_BASE_FREQ,
    fsk_shift: float = DEFAULT_FSK_SHIFT,
    burst_interval: float = DEFAULT_BURST_INTERVAL,
    threshold_factor: float = 5.0,
    window_ms: float = 10.0,
) -> list[tuple[float, int]]:
    """Detect and decode all FSK sync bursts in an audio array.

    Pipeline:
        1. Bandpass filter around the two FSK tones
        2. Compute RMS envelope
        3. Find burst onsets
        4. Decode 16-bit counter from each burst
        5. Validate monotonic ID sequence; warn on gaps; discard outliers

    Returns a list of (absolute_time_seconds, burst_id) pairs, sorted by time.
    The absolute_time is referenced to the start of `audio`.
    """
    # 1. Bandpass: cover both FSK tones with 300 Hz margin on each side
    low_hz = max(1.0, base_freq - 300.0)
    high_hz = base_freq + fsk_shift + 300.0
    filtered = bandpass_filter(audio, sample_rate, low_hz, high_hz)

    # 2. Envelope
    envelope = compute_envelope(filtered, sample_rate, window_ms)

    # 3. Onsets (in envelope-sample units)
    onset_env_indices = find_burst_onsets(
        envelope,
        window_ms=window_ms,
        threshold_factor=threshold_factor,
        burst_interval=burst_interval,
    )

    # Convert envelope indices → audio sample indices
    window_n = max(1, int(window_ms * 1e-3 * sample_rate))
    onset_audio_samples = [idx * window_n for idx in onset_env_indices]

    # 4. Decode each burst
    raw: list[tuple[float, int]] = []
    for onset in onset_audio_samples:
        burst_id = decode_burst(audio, onset, sample_rate, base_freq, fsk_shift)
        if burst_id is None:
            continue  # partial burst at end of recording
        time_sec = onset / sample_rate
        raw.append((time_sec, burst_id))

    if not raw:
        return []

    # 5. Validate: expect monotonically increasing burst IDs
    raw.sort(key=lambda x: x[0])
    validated: list[tuple[float, int]] = [raw[0]]
    for prev, curr in zip(raw, raw[1:]):
        id_delta = curr[1] - prev[1]
        if id_delta < 0:
            warnings.warn(
                f"Non-monotonic burst ID at t={curr[0]:.3f}s "
                f"(got {curr[1]} after {prev[1]}) — discarding",
                stacklevel=2,
            )
            continue
        if id_delta > 1:
            warnings.warn(
                f"Gap of {id_delta - 1} missed burst(s) between IDs "
                f"{prev[1]} and {curr[1]}",
                stacklevel=2,
            )
        validated.append(curr)

    return validated
