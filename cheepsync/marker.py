"""
cheepsync-mark: manual slate marker generator.

Press the button (or spacebar) once with all cameras rolling. The device
emits a ~195ms FSK burst that embeds a unique marker ID, and logs the
exact wall-clock time to a JSON session file.

Use it like a film slate clap: one press per sync point per session.
Each session automatically creates a timestamped log file in the current
directory (e.g. cheepsync_20260406_142315.json).

Platform detection:
    - If gpiozero is importable → Raspberry Pi mode.
      Button on BCM 5 (Pirate Audio A button).
    - Otherwise → keyboard mode.
      Press SPACEBAR to fire a marker, Q or Ctrl+C to quit.

Audio:
    Output is always stereo (L+R identical) for the MAX98357A I2S DAC
    on the Pirate Audio 3W stereo hat. On other devices, stereo is fine too.

Speaker note:
    Small drivers drop off above ~12kHz. Use --base-freq to experiment —
    start at 18000 and step DOWN until cameras reliably pick up the signal.
    Check with Audacity's spectrogram (band 15–21kHz) to confirm detection.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import click
import numpy as np
import sounddevice as sd

from cheepsync.signal import (
    DEFAULT_BASE_FREQ,
    DEFAULT_FSK_SHIFT,
    DEFAULT_SAMPLE_RATE,
    encode_marker,
)

MAX_MARKERS = 256  # 8-bit ID space


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def list_audio_devices() -> None:
    devices = sd.query_devices()
    print(f"{'Index':>5}  {'Name':<45}  {'Out ch':>6}  {'Default SR':>10}")
    print("-" * 72)
    default_out = sd.default.device[1]
    for i, dev in enumerate(devices):
        if dev["max_output_channels"] > 0:
            marker = " *" if i == default_out else "  "
            print(
                f"{i:>5}{marker} {dev['name']:<45}"
                f"  {dev['max_output_channels']:>6}"
                f"  {int(dev['default_samplerate']):>10}"
            )
    print("\n* = system default output")


def _make_stereo(mono: np.ndarray) -> np.ndarray:
    """Duplicate mono signal on both channels for stereo output."""
    return np.column_stack([mono, mono])


# ---------------------------------------------------------------------------
# Session log
# ---------------------------------------------------------------------------

class SessionLog:
    """Incrementally written JSON session log."""

    def __init__(self, path: Path, base_freq: float, fsk_shift: float) -> None:
        self.path = path
        self.started = datetime.now(timezone.utc)
        self.session_id = self.started.strftime("%Y%m%d_%H%M%S")
        self.base_freq = base_freq
        self.fsk_shift = fsk_shift
        self.markers: list[dict] = []
        self._write()

    def record(self, marker_id: int, ts: datetime) -> None:
        self.markers.append({
            "id": marker_id,
            "time": ts.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        })
        self._write()

    def _write(self) -> None:
        doc = {
            "session_id": self.session_id,
            "started": self.started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "base_freq": self.base_freq,
            "fsk_shift": self.fsk_shift,
            "markers": self.markers,
        }
        self.path.write_text(json.dumps(doc, indent=2))


# ---------------------------------------------------------------------------
# Marker firing
# ---------------------------------------------------------------------------

def fire_marker(
    marker_id: int,
    stereo_audio: np.ndarray,
    sample_rate: int,
    log: SessionLog,
) -> None:
    """Play the marker audio and record the timestamp.

    The timestamp is captured before sd.play() so audio output latency
    (typically 10–50ms, device-dependent but consistent) doesn't skew
    the log. The latency is systematic across all markers in a session
    and cancels out in the offset calculation.
    """
    ts = datetime.now(timezone.utc)
    sd.play(stereo_audio, samplerate=sample_rate, blocking=True)
    log.record(marker_id, ts)
    print(f"  [marker {marker_id:3d}  {ts.strftime('%H:%M:%S.%f')[:12]}]")


# ---------------------------------------------------------------------------
# Trigger modes
# ---------------------------------------------------------------------------

def run_keyboard_mode(
    audio_frames: list[np.ndarray],
    sample_rate: int,
    log: SessionLog,
) -> None:
    """Local dev mode: spacebar fires each successive marker."""
    import tty
    import termios

    print("Keyboard mode — press SPACEBAR to fire a marker, Q or Ctrl+C to quit.")

    old_settings = termios.tcgetattr(sys.stdin)
    marker_id = 0
    try:
        tty.setraw(sys.stdin.fileno())
        while marker_id < MAX_MARKERS:
            ch = sys.stdin.read(1)
            if ch == " ":
                fire_marker(marker_id, audio_frames[marker_id], sample_rate, log)
                marker_id += 1
                if marker_id == MAX_MARKERS:
                    print("\nAll 256 marker IDs used. Starting new session to continue.")
                    break
            elif ch in ("\x03", "q", "Q"):  # Ctrl+C or q
                break
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)


def run_gpio_mode(
    audio_frames: list[np.ndarray],
    sample_rate: int,
    log: SessionLog,
) -> None:
    """Raspberry Pi mode: physical button on BCM 5 (Pirate Audio A button)."""
    import gpiozero  # type: ignore[import]

    print("GPIO mode — press the button (BCM 5) to fire a marker, Ctrl+C to quit.")

    marker_id = 0
    lock = threading.Lock()

    def on_press() -> None:
        nonlocal marker_id
        with lock:
            if marker_id >= MAX_MARKERS:
                print("\nAll 256 marker IDs used.")
                return
            mid = marker_id
            marker_id += 1
        fire_marker(mid, audio_frames[mid], sample_rate, log)

    button = gpiozero.Button(5, pull_up=True, bounce_time=0.05)
    button.when_pressed = on_press

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        button.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.option(
    "--base-freq",
    default=DEFAULT_BASE_FREQ,
    show_default=True,
    help="Base FSK tone frequency in Hz (max 20000).",
)
@click.option(
    "--fsk-shift",
    default=DEFAULT_FSK_SHIFT,
    show_default=True,
    help="FSK frequency shift in Hz.",
)
@click.option(
    "--sample-rate",
    default=DEFAULT_SAMPLE_RATE,
    show_default=True,
    help="Audio sample rate in Hz.",
)
@click.option(
    "--device",
    default=None,
    help="sounddevice output device: index number or name substring.",
)
@click.option(
    "--list-devices",
    is_flag=True,
    help="Print available audio output devices and exit.",
)
def main(
    base_freq: float,
    fsk_shift: float,
    sample_rate: int,
    device: str | None,
    list_devices: bool,
) -> None:
    """Emit a unique FSK marker burst on each button press.

    Each press embeds a marker ID (0–255) in the audio signal and logs
    the exact wall-clock time to a JSON file in the current directory.

    Use like a film slate: press once per sync point with all cameras rolling.
    Run cheepsync-sync on the captured video files afterwards to align them.

    \b
    Trigger:
        Raspberry Pi  — physical button on BCM 5 (Pirate Audio A button)
        Other         — press SPACEBAR (Q or Ctrl+C to quit)
    """
    if list_devices:
        list_audio_devices()
        return

    if base_freq > 20_000:
        raise click.BadParameter(
            "base_freq must be ≤ 20000 Hz",
            param_hint="--base-freq",
        )
    if base_freq + fsk_shift > sample_rate / 2:
        raise click.BadParameter(
            f"base_freq + fsk_shift ({base_freq + fsk_shift:.0f} Hz) exceeds "
            f"Nyquist ({sample_rate / 2:.0f} Hz)",
            param_hint="--fsk-shift",
        )

    # Resolve device
    resolved_device: str | int | None = device
    if device is not None:
        try:
            resolved_device = int(device)
        except ValueError:
            pass

    if resolved_device is not None:
        sd.default.device = (None, resolved_device)

    # Pre-render all 256 marker bursts (each ~195ms; total ~50ms of numpy work)
    print("Preparing markers …", end=" ", flush=True)
    mono_frames = [
        encode_marker(i, sample_rate, base_freq, fsk_shift)
        for i in range(MAX_MARKERS)
    ]
    stereo_frames = [_make_stereo(m) for m in mono_frames]
    print("ready.")

    # Create session log
    log_name = f"cheepsync_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path = Path(log_name)
    log = SessionLog(log_path, base_freq, fsk_shift)
    print(f"Session log: {log_path}")

    # Detect trigger mode and run
    try:
        import gpiozero  # type: ignore[import]
        run_gpio_mode(stereo_frames, sample_rate, log)
    except ImportError:
        run_keyboard_mode(stereo_frames, sample_rate, log)

    n = len(log.markers)
    print(f"\nSession ended. {n} marker{'s' if n != 1 else ''} recorded → {log_path}")
