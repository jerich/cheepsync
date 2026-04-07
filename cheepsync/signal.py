"""
Core signal generation and analysis for cheepsync.

All functions are pure (numpy arrays in, numpy arrays out) with no I/O,
making them independently testable without audio hardware or video files.

Marker signal structure (one shot per button press):
    [30ms sync pulse @ base_freq]
    [10ms silence gap]                ← increased to 10ms for reliable gap detection
    [8 FSK bits × 20ms each: base_freq=0, base_freq+fsk_shift=1]
    = 200ms total

The 8-bit marker ID allows 256 unique markers per session.

Detection strategy — three-stage validation:
    1. Rising edge: current RMS energy must be significantly higher than the
       preceding 20ms average (rejects sustained camera electronics noise).
    2. Gap silence: after the 30ms sync pulse, energy must drop substantially
       (rejects any signal that doesn't have the expected quiet gap).
    3. Frequency purity: the sync pulse FFT must show energy primarily at
       base_freq, not at base_freq+fsk_shift (rejects broadband noise and
       signals at the wrong frequency).

Consumer cameras often emit 15–20kHz electronics noise that can exceed a
simple energy threshold. These structural checks reliably reject such noise
because sustained tones have no onset edge and no gap.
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

DEFAULT_BASE_FREQ: float = 18_000.0   # Hz — configurable, see speaker note below
DEFAULT_FSK_SHIFT: float = 500.0      # Hz
DEFAULT_SAMPLE_RATE: int = 48_000     # Hz

# Speaker/mic note:
#   Small speaker drivers (e.g. Pirate Audio) roll off above 12–14kHz.
#   Consumer camera mics vary: some pick up 18kHz well, others attenuate above
#   15kHz. If detection is unreliable, step --base-freq DOWN in 500Hz increments.
#   Use Audacity's spectrogram (band 15–21kHz) to confirm the tone is present
#   in recordings before troubleshooting detection thresholds.
#
#   Camera electronics noise near 18–20kHz is common. If false positives
#   persist after raising --threshold, try a different --base-freq that does
#   not coincide with your camera's noise floor.

# Marker timing constants (seconds)
_SYNC_PULSE_DUR = 0.030   # 30 ms
_GAP_DUR = 0.010          # 10 ms (gap after sync pulse — must be clearly silent)
_BIT_DUR = 0.020          # 20 ms per FSK bit
_NUM_BITS = 8

# Total marker duration: 30 + 10 + 8×20 = 200ms
MARKER_DURATION = _SYNC_PULSE_DUR + _GAP_DUR + _NUM_BITS * _BIT_DUR  # 0.200 s

# Detection parameters
# Minimum spacing between detected markers.  The marker itself is 200ms, so
# 250ms gives a 50ms guard band — enough to detect presses ~300–340ms apart
# (a natural rapid-tap rate) while preventing the same marker triggering twice.
MIN_MARKER_SPACING = 0.25   # seconds (was 0.5; real-world rapid presses can be ~340ms apart)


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

    # Sync pulse — always at base_freq (purity check depends on this)
    segments.append(make_tone(base_freq, _SYNC_PULSE_DUR, sample_rate, amplitude))

    # Silence gap — must be quiet for gap validation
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
    """Butterworth bandpass via SOS form (numerically stable near Nyquist).

    At 48kHz, 18–20kHz is 0.75–0.833 of Nyquist — the standard ba-form
    transfer function is ill-conditioned there; SOS is mandatory.
    """
    nyq = sample_rate / 2.0
    low = low_hz / nyq
    high = min(high_hz / nyq, 0.999)
    sos = sp_signal.butter(order, [low, high], btype="band", output="sos")
    return sp_signal.sosfilt(sos, audio.astype(np.float64)).astype(np.float32)


def compute_envelope(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    window_ms: float = 5.0,
) -> npt.NDArray[np.float32]:
    """RMS energy envelope in non-overlapping windows."""
    window_n = max(1, int(window_ms * 1e-3 * sample_rate))
    pad = (-len(audio)) % window_n
    padded = np.concatenate([audio, np.zeros(pad, dtype=np.float32)]) if pad else audio
    frames = padded.reshape(-1, window_n)
    return np.sqrt(np.mean(frames ** 2, axis=1)).astype(np.float32)


def find_marker_onsets(
    envelope: npt.NDArray[np.float32],
    window_ms: float = 5.0,
    threshold_factor: float = 3.0,
    min_spacing_sec: float = MIN_MARKER_SPACING,
    rise_factor: float = 2.0,
    lookback_windows: int = 4,
) -> list[int]:
    """Detect marker onset candidates in an RMS envelope array.

    Two-condition detection (both must be satisfied):

    1. Absolute threshold: envelope[i] > median(quiet_half) × threshold_factor
       — the classic noise-floor test.  Default 3× is intentionally lenient;
       the gap-silence check in _validate_onset is the primary false-positive
       gate, so we prefer not to miss real markers here.

    2. Rising edge: envelope[i] > mean(envelope[i-lookback_windows : i]) × rise_factor
       — the current window must be significantly louder than the preceding
       20ms (4 × 5ms lookback).  Default 2× handles environments with
       significant broadband ambient noise (roller rink, outdoors, etc.).
       Camera electronics noise that isn't pulsed shows a rise ratio of ~1
       and is still rejected; the gap check handles pulsed bursts.

    Returns onset indices in envelope-sample units.
    """
    if len(envelope) == 0:
        return []

    sorted_env = np.sort(envelope)
    noise_floor = float(np.median(sorted_env[: max(1, len(sorted_env) // 2)]))
    threshold = noise_floor * threshold_factor

    window_sec = window_ms * 1e-3
    refractory_samples = int(min_spacing_sec / window_sec)

    onsets: list[int] = []
    i = 0
    while i < len(envelope):
        if envelope[i] > threshold:
            # Rising edge check
            lb_start = max(0, i - lookback_windows)
            if lb_start < i:
                preceding_mean = float(np.mean(envelope[lb_start:i]))
            else:
                preceding_mean = 0.0

            # Accept if: preceding is silent OR current is rise_factor× louder
            is_rising = (
                preceding_mean < threshold * 0.1
                or envelope[i] / (preceding_mean + 1e-12) >= rise_factor
            )

            if is_rising:
                onsets.append(i)
                i += refractory_samples
            else:
                i += 1
        else:
            i += 1

    return onsets


def _validate_onset(
    filtered_audio: npt.NDArray[np.float32],
    onset_sample: int,
    sample_rate: int,
    base_freq: float,
    fsk_shift: float,
    min_purity_ratio: float = 2.0,
    max_gap_ratio: float = 0.6,
) -> tuple[bool, str]:
    """Structural validation of a candidate marker onset.

    Checks (both must pass):

    1. Gap silence: the 10ms gap after the 30ms sync pulse must be significantly
       quieter than the sync pulse itself. Ratio must be < max_gap_ratio.
       Rejects: sustained tones, camera noise that isn't pulsed.

    2. Frequency purity: within the 30ms sync pulse, energy at base_freq must
       be at least min_purity_ratio × the energy at base_freq+fsk_shift.
       The sync pulse is always at base_freq only, so broadband noise or a
       signal at the wrong frequency fails this check.

    Returns (passed: bool, reason: str).
    """
    sync_n = int(_SYNC_PULSE_DUR * sample_rate)
    gap_n = int(_GAP_DUR * sample_rate)

    sync_end = onset_sample + sync_n
    gap_end = sync_end + gap_n

    if gap_end > len(filtered_audio):
        return False, "truncated"

    # --- 1. Gap silence check ---
    sync_rms = float(np.sqrt(np.mean(
        filtered_audio[onset_sample:sync_end].astype(np.float64) ** 2
    )))
    gap_rms = float(np.sqrt(np.mean(
        filtered_audio[sync_end:gap_end].astype(np.float64) ** 2
    )))

    if sync_rms < 1e-10:
        return False, "sync pulse has no energy"

    gap_ratio = gap_rms / sync_rms
    if gap_ratio > max_gap_ratio:
        return False, f"gap not silent (gap/sync RMS = {gap_ratio:.2f} > {max_gap_ratio})"

    # --- 2. Frequency purity check ---
    sync_window = filtered_audio[onset_sample:sync_end].astype(np.float64)
    sync_window = sync_window * np.hanning(len(sync_window))

    fft_n = 1
    while fft_n < len(sync_window):
        fft_n <<= 1
    spectrum = np.abs(np.fft.rfft(sync_window, n=fft_n))
    freqs = np.fft.rfftfreq(fft_n, d=1.0 / sample_rate)

    bin0 = int(np.argmin(np.abs(freqs - base_freq)))
    bin1 = int(np.argmin(np.abs(freqs - (base_freq + fsk_shift))))

    e0 = spectrum[bin0]
    e1 = spectrum[bin1]

    if e1 > 0 and e0 / e1 < min_purity_ratio:
        return False, f"sync pulse not pure (base/shift ratio = {e0/e1:.2f} < {min_purity_ratio})"

    return True, "ok"


def decode_marker(
    audio: npt.NDArray[np.float32],
    onset_sample: int,
    sample_rate: int,
    base_freq: float = DEFAULT_BASE_FREQ,
    fsk_shift: float = DEFAULT_FSK_SHIFT,
) -> Optional[int]:
    """Decode the 8-bit FSK marker ID from a validated onset.

    Skips the 30ms sync pulse + 10ms gap, then reads 8 FSK bits of 20ms each.
    Returns the decoded integer (0–255), or None if the recording is truncated.
    """
    skip_n = int((_SYNC_PULSE_DUR + _GAP_DUR) * sample_rate)
    bit_n = int(_BIT_DUR * sample_rate)
    data_start = onset_sample + skip_n

    bits: list[int] = []
    for i in range(_NUM_BITS):
        seg_start = data_start + i * bit_n
        seg_end = seg_start + bit_n
        if seg_end > len(audio):
            return None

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
    threshold_factor: float = 3.0,
    window_ms: float = 5.0,
    rise_factor: float = 2.0,
    max_gap_ratio: float = 0.6,
    debug: bool = False,
) -> list[tuple[float, int]]:
    """Detect and decode all FSK markers in an audio array.

    Pipeline:
        1. Bandpass filter around the two FSK tones
        2. Compute RMS envelope
        3. Find candidate onsets (absolute threshold + rising-edge condition)
        4. Structural validation: gap silence + sync pulse frequency purity
        5. Decode 8-bit ID from validated onsets
        6. Deduplicate: keep first occurrence of each marker_id

    Returns list of (absolute_time_seconds, marker_id) sorted by time.

    Set debug=True to print validation pass/fail reasons for every candidate.
    """
    low_hz = max(1.0, base_freq - 300.0)
    high_hz = base_freq + fsk_shift + 300.0
    filtered = bandpass_filter(audio, sample_rate, low_hz, high_hz)

    envelope = compute_envelope(filtered, sample_rate, window_ms)

    onset_env_indices = find_marker_onsets(
        envelope,
        window_ms=window_ms,
        threshold_factor=threshold_factor,
        rise_factor=rise_factor,
    )

    window_n = max(1, int(window_ms * 1e-3 * sample_rate))
    onset_audio_samples = [idx * window_n for idx in onset_env_indices]

    raw: list[tuple[float, int]] = []
    for onset in onset_audio_samples:
        t = onset / sample_rate
        passed, reason = _validate_onset(filtered, onset, sample_rate, base_freq, fsk_shift,
                                           max_gap_ratio=max_gap_ratio)
        if debug:
            print(f"    onset t={t:.3f}s → validation: {reason}")
        if not passed:
            continue

        marker_id = decode_marker(filtered, onset, sample_rate, base_freq, fsk_shift)
        if marker_id is None:
            if debug:
                print(f"    onset t={t:.3f}s → decode: truncated")
            continue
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
