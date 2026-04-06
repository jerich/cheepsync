"""
cheepsync-sync: detect FSK sync bursts in multiple video files and produce
time-aligned output files.

Workflow:
    1. Extract audio from each video via ffmpeg (piped, no temp files).
    2. Run the cheepsync burst detector on each audio track.
    3. Compute the time offset between every camera and the reference
       (the camera whose recording started latest, i.e. has the highest
       first-burst ID — it needs no prepend; all others get blank prepended).
    4. Write an offsets.json report.
    5. Unless --no-reencode: prepend a black/silent segment to each
       non-reference video and apply a low-pass filter to remove sync tones.

ffmpeg and ffprobe must be installed and on PATH.

VFR video (variable frame rate, common on iPhones) is detected automatically;
those files are re-encoded with -vsync cfr to avoid playback drift after concat.

Video fps is read from each source file — no user flag needed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from statistics import median
from typing import Optional

import click
import numpy as np

from cheepsync.signal import (
    DEFAULT_BASE_FREQ,
    DEFAULT_BURST_INTERVAL,
    DEFAULT_FSK_SHIFT,
    DEFAULT_SAMPLE_RATE,
    analyze_audio,
)

# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------

def _require_ffmpeg() -> None:
    """Exit with a clear error if ffmpeg or ffprobe are not on PATH."""
    missing = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
    if missing:
        click.echo(
            f"Error: {', '.join(missing)} not found. "
            "Install ffmpeg (https://ffmpeg.org/download.html) and ensure it is on PATH.",
            err=True,
        )
        sys.exit(1)


def get_video_metadata(video_path: Path) -> dict:
    """Return basic metadata for a video file via ffprobe.

    Keys: duration (float, seconds), fps (float), width (int), height (int),
          vcodec (str), acodec (str), arate (int), is_vfr (bool).
    """
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {result.stderr.strip()}")

    data = json.loads(result.stdout)
    streams = data.get("streams", [])

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def parse_fps(rate_str: str) -> float:
        """Parse '30000/1001' or '30' style strings."""
        if "/" in rate_str:
            num, den = rate_str.split("/")
            return float(num) / float(den) if float(den) else 0.0
        return float(rate_str)

    fps = 0.0
    is_vfr = False
    width = height = 0
    vcodec = ""
    duration = 0.0

    if video_stream:
        r_fps = parse_fps(video_stream.get("r_frame_rate", "0/1"))
        avg_fps = parse_fps(video_stream.get("avg_frame_rate", "0/1"))
        fps = avg_fps if avg_fps > 0 else r_fps
        # VFR if r_frame_rate and avg_frame_rate differ by more than 1%
        if r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) / r_fps > 0.01:
            is_vfr = True
        width = int(video_stream.get("width", 0))
        height = int(video_stream.get("height", 0))
        vcodec = video_stream.get("codec_name", "")
        duration_str = video_stream.get("duration") or video_stream.get("tags", {}).get("DURATION")
        if duration_str:
            try:
                duration = float(duration_str)
            except ValueError:
                pass

    acodec = ""
    arate = 48000
    if audio_stream:
        acodec = audio_stream.get("codec_name", "")
        try:
            arate = int(audio_stream.get("sample_rate", 48000))
        except (ValueError, TypeError):
            arate = 48000
        if duration == 0.0:
            dur_str = audio_stream.get("duration", "0")
            try:
                duration = float(dur_str)
            except ValueError:
                pass

    return {
        "duration": duration,
        "fps": fps,
        "width": width,
        "height": height,
        "vcodec": vcodec,
        "acodec": acodec,
        "arate": arate,
        "is_vfr": is_vfr,
    }


def extract_audio_to_numpy(
    video_path: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Extract mono audio from a video file as a float32 numpy array.

    Uses ffmpeg with pipe output — no temp files.
    Memory: ~690 MB per hour at 48kHz mono float32. Fine for typical shoots.
    """
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vn",              # drop video
        "-ac", "1",         # downmix to mono
        "-ar", str(sample_rate),
        "-f", "f32le",      # raw float32 little-endian
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed for {video_path}:\n"
            + result.stderr.decode(errors="replace").strip()
        )
    return np.frombuffer(result.stdout, dtype=np.float32)


# ---------------------------------------------------------------------------
# Offset computation
# ---------------------------------------------------------------------------

def compute_sync_offsets(
    detections: dict[str, list[tuple[float, int]]],
    burst_interval: float = DEFAULT_BURST_INTERVAL,
) -> dict:
    """Compute per-camera prepend durations from burst detection results.

    Strategy:
        For each burst detection (t_in_recording, burst_id), we can estimate
        when the camera started recording relative to the generator:

            T_start = burst_id * burst_interval - t_in_recording

        Taking the median across all detected bursts for each camera gives a
        robust estimate even if a few bursts are missed or misdetected.

        The reference camera is the one with the highest T_start (it started
        recording latest, so it needs no blank prepended). All other cameras
        are prepended by (T_start_ref - T_start_cam) seconds.

    Confidence is based on the number of burst detections per camera:
        high   ≥ 20 bursts
        medium  5 – 19 bursts
        low    < 5 bursts (warn; output may be inaccurate)

    Returns a dict suitable for JSON serialisation.
    """
    names = list(detections.keys())

    if len(names) < 2:
        raise ValueError("Need at least 2 video files to compute sync offsets.")

    # Estimate T_start for every camera
    t_starts: dict[str, float] = {}
    burst_counts: dict[str, int] = {}
    for name, bursts in detections.items():
        if not bursts:
            t_starts[name] = 0.0
            burst_counts[name] = 0
            continue
        estimates = [bid * burst_interval - t for t, bid in bursts]
        t_starts[name] = float(median(estimates))
        burst_counts[name] = len(bursts)

    # Reference = camera that started recording latest (highest T_start)
    reference = max(names, key=lambda n: t_starts[n])
    t_ref = t_starts[reference]

    offsets: dict[str, dict] = {}
    for name in names:
        bursts = detections[name]
        first_bid = min((bid for _, bid in bursts), default=0)

        if name == reference:
            offsets[name] = {
                "prepend_seconds": 0.0,
                "first_burst_id": first_bid,
                "burst_count": burst_counts[name],
            }
        else:
            prepend = t_ref - t_starts[name]
            offsets[name] = {
                "prepend_seconds": max(0.0, prepend),
                "first_burst_id": first_bid,
                "burst_count": burst_counts[name],
            }

    min_bursts = min(burst_counts.values()) if burst_counts else 0
    if min_bursts < 5:
        confidence = "low"
    elif min_bursts < 20:
        confidence = "medium"
    else:
        confidence = "high"

    return {
        "reference": reference,
        "burst_interval_seconds": burst_interval,
        "confidence": confidence,
        "min_burst_count": min_bursts,
        "offsets": offsets,
    }


# ---------------------------------------------------------------------------
# Video re-encoding
# ---------------------------------------------------------------------------

def prepend_blank_and_filter(
    video_path: Path,
    prepend_seconds: float,
    output_path: Path,
    metadata: dict,
    lowpass_hz: int = 16_000,
    verbose: bool = False,
) -> None:
    """Prepend a black/silent segment and apply a low-pass audio filter.

    Produces a video file at `output_path` where:
        - The first `prepend_seconds` seconds are black frames + silence.
        - The original content follows.
        - Audio is low-pass filtered at `lowpass_hz` to remove sync tones.

    Video codec: copied where possible (-c:v copy) for speed and quality.
    VFR sources force a full re-encode with -vsync cfr to avoid concat drift.
    Audio is always re-encoded to AAC.
    """
    fps = metadata["fps"] or 30.0
    width = metadata["width"] or 1920
    height = metadata["height"] or 1080
    arate = metadata["arate"] or 48_000
    is_vfr = metadata["is_vfr"]

    # Minimum prepend = one frame; skip entirely if prepend is 0
    min_prepend = 1.0 / fps if fps > 0 else 1.0 / 30.0
    if prepend_seconds < min_prepend:
        if verbose:
            click.echo(f"  Prepend {prepend_seconds:.3f}s < 1 frame — copying with only lowpass filter")
        _apply_lowpass_only(video_path, output_path, lowpass_hz, is_vfr, verbose)
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        blank_path = tmp / "blank.mp4"
        concat_list = tmp / "concat.txt"

        # Step 1: generate black/silent blank clip
        if verbose:
            click.echo(f"  Generating {prepend_seconds:.3f}s blank clip …")

        blank_cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=black:size={width}x{height}:rate={fps:.6f}:duration={prepend_seconds:.6f}",
            "-f", "lavfi",
            "-i", f"anullsrc=channel_layout=stereo:sample_rate={arate}:duration={prepend_seconds:.6f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "51",
            "-c:a", "aac", "-b:a", "32k",
            "-t", f"{prepend_seconds:.6f}",
            str(blank_path),
        ]
        _run_ffmpeg(blank_cmd, verbose)

        # Step 2: write concat list
        concat_list.write_text(
            f"file '{blank_path}'\nfile '{video_path.resolve()}'\n"
        )

        # Step 3: concat + lowpass
        if verbose:
            click.echo(f"  Concatenating and filtering → {output_path.name} …")

        v_codec_args = ["-c:v", "libx264", "-preset", "fast", "-vsync", "cfr"] if is_vfr else ["-c:v", "copy"]

        concat_cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            *v_codec_args,
            "-af", f"lowpass=f={lowpass_hz}",
            "-c:a", "aac", "-b:a", "192k",
            str(output_path),
        ]
        _run_ffmpeg(concat_cmd, verbose)


def _apply_lowpass_only(
    video_path: Path,
    output_path: Path,
    lowpass_hz: int,
    is_vfr: bool,
    verbose: bool,
) -> None:
    v_codec_args = ["-c:v", "libx264", "-preset", "fast", "-vsync", "cfr"] if is_vfr else ["-c:v", "copy"]
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        *v_codec_args,
        "-af", f"lowpass=f={lowpass_hz}",
        "-c:a", "aac", "-b:a", "192k",
        str(output_path),
    ]
    _run_ffmpeg(cmd, verbose)


def _run_ffmpeg(cmd: list[str], verbose: bool) -> None:
    result = subprocess.run(
        cmd,
        capture_output=not verbose,
        text=False,
    )
    if result.returncode != 0:
        err = result.stderr.decode(errors="replace") if result.stderr else ""
        raise RuntimeError(f"ffmpeg command failed:\n{' '.join(cmd)}\n{err.strip()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.argument("videos", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--base-freq", default=DEFAULT_BASE_FREQ, show_default=True,
    help="Base FSK frequency used during generation (Hz).",
)
@click.option(
    "--fsk-shift", default=DEFAULT_FSK_SHIFT, show_default=True,
    help="FSK frequency shift used during generation (Hz).",
)
@click.option(
    "--burst-interval", default=DEFAULT_BURST_INTERVAL, show_default=True,
    help="Burst interval used during generation (seconds).",
)
@click.option(
    "--sample-rate", default=DEFAULT_SAMPLE_RATE, show_default=True,
    help="Sample rate for audio analysis (Hz). Should match recording device.",
)
@click.option(
    "--output-dir", default=".", show_default=True, type=click.Path(path_type=Path),
    help="Directory for re-encoded output files.",
)
@click.option(
    "--json-out", default="offsets.json", show_default=True,
    help="Filename for the JSON offset report (written to --output-dir).",
)
@click.option(
    "--lowpass-hz", default=16_000, show_default=True,
    help="Low-pass filter cutoff for output audio (Hz). Removes sync tones.",
)
@click.option(
    "--no-reencode", is_flag=True,
    help="Output JSON report only; skip video re-encoding.",
)
@click.option(
    "--threshold", default=5.0, show_default=True,
    help="Burst detection threshold factor (noise_floor × factor). "
         "Increase if false positives; decrease if bursts are missed.",
)
@click.option("--verbose", is_flag=True)
def main(
    videos: tuple[Path, ...],
    base_freq: float,
    fsk_shift: float,
    burst_interval: float,
    sample_rate: int,
    output_dir: Path,
    json_out: str,
    lowpass_hz: int,
    no_reencode: bool,
    threshold: float,
    verbose: bool,
) -> None:
    """Align multiple videos using embedded FSK sync bursts.

    Detects cheepsync bursts in each VIDEO file, computes inter-camera offsets,
    writes an offset JSON report, and (unless --no-reencode) produces re-encoded
    video files with blank video prepended and sync tones filtered out.

    The --base-freq, --fsk-shift, and --burst-interval values must match those
    used when running cheepsync-gen during the recording session.

    \b
    Example:
        cheepsync-sync cam_a.mp4 cam_b.mp4 cam_c.mp4 --output-dir ./synced
    """
    _require_ffmpeg()

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Step 1: Detect bursts in each video
    # -----------------------------------------------------------------------
    detections: dict[str, list[tuple[float, int]]] = {}
    metadatas: dict[str, dict] = {}

    for video in videos:
        video = video.resolve()
        click.echo(f"Analysing {video.name} …")

        meta = get_video_metadata(video)
        metadatas[str(video)] = meta

        if verbose:
            click.echo(
                f"  {meta['width']}x{meta['height']} @ {meta['fps']:.2f}fps  "
                f"{'VFR ' if meta['is_vfr'] else ''}"
                f"duration={meta['duration']:.1f}s"
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            audio = extract_audio_to_numpy(video, sample_rate)
            bursts = analyze_audio(
                audio,
                sample_rate=sample_rate,
                base_freq=base_freq,
                fsk_shift=fsk_shift,
                burst_interval=burst_interval,
                threshold_factor=threshold,
            )

        for w in caught:
            click.echo(f"  Warning: {w.message}", err=True)

        if not bursts:
            click.echo(
                f"  Warning: no sync bursts detected in {video.name}. "
                "Check --base-freq matches the generator setting, or try --threshold.",
                err=True,
            )
        else:
            first_t, first_id = bursts[0]
            last_t, last_id = bursts[-1]
            click.echo(
                f"  Detected {len(bursts)} bursts  "
                f"(IDs {first_id}–{last_id},  "
                f"t={first_t:.2f}s–{last_t:.2f}s)"
            )

        detections[str(video)] = bursts

    # -----------------------------------------------------------------------
    # Step 2: Compute offsets
    # -----------------------------------------------------------------------
    click.echo("\nComputing sync offsets …")
    try:
        offset_report = compute_sync_offsets(detections, burst_interval)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    confidence = offset_report["confidence"]
    n_bursts = offset_report["min_burst_count"]
    ref = Path(offset_report["reference"]).name
    click.echo(
        f"Reference camera: {ref}  |  confidence: {confidence}  |  "
        f"min bursts detected: {n_bursts}"
    )
    if confidence == "low":
        click.echo(
            "Warning: low confidence sync. Consider recording longer or "
            "checking that sync tones are audible to the cameras.",
            err=True,
        )

    for path_str, info in offset_report["offsets"].items():
        prepend = info["prepend_seconds"]
        name = Path(path_str).name
        click.echo(f"  {name}:  prepend {prepend:.3f}s")

    # -----------------------------------------------------------------------
    # Step 3: Write JSON report
    # -----------------------------------------------------------------------
    json_path = output_dir / json_out
    # Make paths relative for portability
    portable_report = dict(offset_report)
    portable_report["offsets"] = {
        Path(k).name: v for k, v in offset_report["offsets"].items()
    }
    portable_report["reference"] = Path(offset_report["reference"]).name
    json_path.write_text(json.dumps(portable_report, indent=2))
    click.echo(f"\nOffset report written to {json_path}")

    # -----------------------------------------------------------------------
    # Step 4: Re-encode
    # -----------------------------------------------------------------------
    if no_reencode:
        click.echo("Skipping re-encode (--no-reencode).")
        return

    click.echo("\nRe-encoding …")
    for path_str, info in offset_report["offsets"].items():
        video_path = Path(path_str)
        prepend = info["prepend_seconds"]
        stem = video_path.stem
        suffix = video_path.suffix or ".mp4"
        out_path = output_dir / f"{stem}_synced{suffix}"
        meta = metadatas[path_str]

        click.echo(f"  {video_path.name} → {out_path.name}  (prepend {prepend:.3f}s)")
        try:
            prepend_blank_and_filter(
                video_path=video_path,
                prepend_seconds=prepend,
                output_path=out_path,
                metadata=meta,
                lowpass_hz=lowpass_hz,
                verbose=verbose,
            )
        except RuntimeError as e:
            click.echo(f"  Error: {e}", err=True)
            sys.exit(1)

    click.echo("\nDone. Load the *_synced files into your editor and align by start time.")
