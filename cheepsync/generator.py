"""
cheepsync-gen: continuous FSK sync burst generator.

Plays an infinite stream of FSK sync bursts through a chosen audio output
device. Designed for acoustic broadcast — place the device within ~3m of
all cameras so every camera's internal mic picks up the signal.

Architecture:
    - Main thread: sounddevice OutputStream with a callback that reads from a
      pre-rendered ring buffer.
    - Background thread: pre-renders the next burst while the current one plays,
      keeping a queue of 3 bursts (6 seconds of headroom on Pi Zero).

Counter starts at 0 on each run and wraps at 65536 (burst_id 0–65535).
For a shoot day, keep the generator running continuously — restarting resets
the counter, which breaks sync with recordings from the previous session.

Raspberry Pi / Pirate Audio (3W stereo amp):
    The MAX98357A I2S DAC appears as an ALSA device. Use --list-devices to
    find its name, then pass it via --device. Output is always stereo (L+R
    identical signal) because the MAX98357A expects a stereo I2S stream.

Speaker note:
    Small drivers drop off sharply above 12–14kHz. Use --base-freq to
    experiment — start from 18000 and step DOWN until the signal is reliably
    detected by your cameras at recording distance. Audacity's spectrogram
    view (17–21kHz band) is useful for confirming detection.
"""

from __future__ import annotations

import queue
import sys
import threading
import time

import click
import numpy as np
import sounddevice as sd

from cheepsync.signal import (
    DEFAULT_BASE_FREQ,
    DEFAULT_BURST_INTERVAL,
    DEFAULT_FSK_SHIFT,
    DEFAULT_SAMPLE_RATE,
    encode_burst,
)

_QUEUE_DEPTH = 3  # pre-rendered blocks in flight


def list_audio_devices() -> None:
    """Print a formatted table of available sounddevice devices."""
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


def run_generator(
    base_freq: float,
    fsk_shift: float,
    burst_interval: float,
    sample_rate: int,
    device: str | int | None,
    verbose: bool,
) -> None:
    """Main generator loop. Runs until KeyboardInterrupt."""

    burst_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=_QUEUE_DEPTH)
    stop_event = threading.Event()
    counter = [0]  # mutable so the render thread can read it

    def render_thread() -> None:
        burst_id = 0
        while not stop_event.is_set():
            burst = encode_burst(
                burst_id % 0x10000,
                sample_rate=sample_rate,
                base_freq=base_freq,
                fsk_shift=fsk_shift,
                burst_interval=burst_interval,
            )
            # stereo: duplicate mono signal on both channels
            stereo = np.column_stack([burst, burst])
            try:
                burst_queue.put(stereo, timeout=1.0)
            except queue.Full:
                continue
            counter[0] = burst_id
            burst_id += 1

    # Stream state
    current_block: list[np.ndarray | None] = [None]
    block_pos: list[int] = [0]

    def audio_callback(
        outdata: np.ndarray,
        frames: int,
        _time,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(f"[audio] {status}", file=sys.stderr)

        remaining = frames
        out_pos = 0

        while remaining > 0:
            if current_block[0] is None or block_pos[0] >= len(current_block[0]):
                try:
                    current_block[0] = burst_queue.get_nowait()
                    block_pos[0] = 0
                except queue.Empty:
                    # Buffer underrun — fill with silence rather than crash
                    outdata[out_pos:] = 0
                    print("[audio] buffer underrun — queue empty", file=sys.stderr)
                    return

            block = current_block[0]
            available = len(block) - block_pos[0]
            to_copy = min(remaining, available)
            outdata[out_pos : out_pos + to_copy] = block[block_pos[0] : block_pos[0] + to_copy]
            block_pos[0] += to_copy
            out_pos += to_copy
            remaining -= to_copy

    # Start render thread
    t = threading.Thread(target=render_thread, daemon=True)
    t.start()

    # Pre-fill queue before opening the stream
    while burst_queue.qsize() < _QUEUE_DEPTH:
        time.sleep(0.05)

    if verbose:
        print(
            f"cheepsync-gen starting: base_freq={base_freq:.0f} Hz  "
            f"fsk_shift={fsk_shift:.0f} Hz  interval={burst_interval:.2f}s  "
            f"sample_rate={sample_rate} Hz"
        )
        print("Press Ctrl+C to stop.\n")

    try:
        with sd.OutputStream(
            samplerate=sample_rate,
            channels=2,
            dtype="float32",
            device=device,
            blocksize=int(sample_rate * 0.1),  # 100ms callback granularity
            callback=audio_callback,
        ):
            elapsed = 0.0
            last_id = -1
            while True:
                time.sleep(burst_interval)
                elapsed += burst_interval
                current_id = counter[0]
                if verbose and current_id != last_id:
                    print(f"  [burst {current_id:05d}  t={elapsed:.1f}s]")
                    last_id = current_id
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stop_event.set()


@click.command()
@click.option(
    "--base-freq",
    default=DEFAULT_BASE_FREQ,
    show_default=True,
    help="Base FSK tone frequency in Hz. Max 20000 (Nyquist at 48kHz = 24000).",
)
@click.option(
    "--fsk-shift",
    default=DEFAULT_FSK_SHIFT,
    show_default=True,
    help="FSK frequency shift in Hz (bit-1 tone = base_freq + fsk_shift).",
)
@click.option(
    "--burst-interval",
    default=DEFAULT_BURST_INTERVAL,
    show_default=True,
    help="Seconds between burst onsets.",
)
@click.option(
    "--sample-rate",
    default=DEFAULT_SAMPLE_RATE,
    show_default=True,
    help="Audio sample rate in Hz (44100 or 48000 recommended).",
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
@click.option(
    "--verbose",
    is_flag=True,
    help="Print burst counter and timing to stdout.",
)
def main(
    base_freq: float,
    fsk_shift: float,
    burst_interval: float,
    sample_rate: int,
    device: str | None,
    list_devices: bool,
    verbose: bool,
) -> None:
    """Emit periodic FSK sync bursts for multi-camera video synchronization.

    The signal is broadcast acoustically — place this device within ~3m of
    all cameras so their internal microphones can pick it up.

    After recording, run cheepsync-sync on the captured video files to detect
    these bursts and produce time-aligned output files.
    """
    if list_devices:
        list_audio_devices()
        return

    if base_freq > 20_000:
        raise click.BadParameter(
            "base_freq must be ≤ 20000 Hz (Nyquist limit for 48kHz recording)",
            param_hint="--base-freq",
        )
    if base_freq + fsk_shift > sample_rate / 2:
        raise click.BadParameter(
            f"base_freq + fsk_shift ({base_freq + fsk_shift:.0f} Hz) exceeds "
            f"Nyquist limit ({sample_rate / 2:.0f} Hz for {sample_rate} Hz sample rate)",
            param_hint="--fsk-shift",
        )

    # Resolve device: try integer conversion first
    resolved_device: str | int | None = device
    if device is not None:
        try:
            resolved_device = int(device)
        except ValueError:
            pass  # leave as string substring — sounddevice handles it

    run_generator(
        base_freq=base_freq,
        fsk_shift=fsk_shift,
        burst_interval=burst_interval,
        sample_rate=sample_rate,
        device=resolved_device,
        verbose=verbose,
    )
