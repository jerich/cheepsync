"""
cheepsync-sync: detect FSK markers in video files and produce aligned output.

Two modes:

  --find  (report only)
      Detects all markers in each video, prints a table showing which marker
      IDs appear in which files and at what time, and writes a JSON report.
      No video re-encoding. Use this first to verify detection before committing
      to a full re-encode.

  default (prepend + filter)
      Finds common markers across all cameras, computes the time offset for
      each camera, prepends a black/silent segment to earlier-starting cameras,
      applies a low-pass filter to remove sync tones, and writes output files.

Sync math:
    For any marker M detected in multiple cameras:
        prepend_X = t_X[M] - t_ref[M]
    where t_X[M] is the time marker M appears in camera X's recording, and
    the reference camera is whichever camera has the smallest t[M] (it started
    recording most recently, so it needs no prepend).
    With multiple common markers, the median of prepend estimates is used for
    robustness against a single misdetected marker.

ffmpeg and ffprobe must be installed and on PATH.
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
    DEFAULT_FSK_SHIFT,
    DEFAULT_SAMPLE_RATE,
    analyze_audio,
)

# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------

def _require_ffmpeg() -> None:
    missing = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
    if missing:
        click.echo(
            f"Error: {', '.join(missing)} not found. "
            "Install ffmpeg and ensure it is on PATH.",
            err=True,
        )
        sys.exit(1)


def get_video_metadata(video_path: Path) -> dict:
    """Return basic metadata for a video file via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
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
        if "/" in rate_str:
            num, den = rate_str.split("/")
            return float(num) / float(den) if float(den) else 0.0
        return float(rate_str)

    fps = is_vfr = False
    width = height = 0
    vcodec = ""
    duration = 0.0
    fps = 0.0

    if video_stream:
        r_fps = parse_fps(video_stream.get("r_frame_rate", "0/1"))
        avg_fps = parse_fps(video_stream.get("avg_frame_rate", "0/1"))
        fps = avg_fps if avg_fps > 0 else r_fps
        is_vfr = bool(r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) / r_fps > 0.01)
        width = int(video_stream.get("width", 0))
        height = int(video_stream.get("height", 0))
        vcodec = video_stream.get("codec_name", "")
        dur_str = video_stream.get("duration") or video_stream.get("tags", {}).get("DURATION")
        if dur_str:
            try:
                duration = float(dur_str)
            except ValueError:
                pass

    acodec = ""
    arate = 48_000
    if audio_stream:
        acodec = audio_stream.get("codec_name", "")
        try:
            arate = int(audio_stream.get("sample_rate", 48_000))
        except (ValueError, TypeError):
            arate = 48_000
        if duration == 0.0:
            try:
                duration = float(audio_stream.get("duration", "0"))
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
    """Extract mono audio from a video file as a float32 numpy array via ffmpeg pipe."""
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn", "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le", "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed for {video_path}:\n"
            + result.stderr.decode(errors="replace").strip()
        )
    return np.frombuffer(result.stdout, dtype=np.float32)


# ---------------------------------------------------------------------------
# Sync offset computation
# ---------------------------------------------------------------------------

def compute_sync_offsets(
    detections: dict[str, list[tuple[float, int]]],
) -> dict:
    """Compute per-camera prepend durations from marker detection results.

    For each marker M detected in multiple cameras:
        prepend_X = t_X[M] - t_ref[M]

    where t_ref is the camera in which M appears earliest (that camera
    started recording most recently and needs no prepend).

    With multiple common markers, the median of individual prepend estimates
    is used for robustness.

    Confidence (based on number of markers detected in every camera):
        high    ≥ 3 universal markers
        medium  2 universal markers
        low     1 universal marker
        error   0 universal markers
    """
    names = list(detections.keys())
    if len(names) < 2:
        raise ValueError("Need at least 2 video files to compute sync offsets.")

    # Build per-camera lookup: {marker_id: time_in_recording}
    id_to_time: dict[str, dict[int, float]] = {
        name: {mid: t for t, mid in bursts}
        for name, bursts in detections.items()
    }

    # Universal markers: present in ALL cameras
    sets = [set(d.keys()) for d in id_to_time.values()]
    universal_ids = set.intersection(*sets)

    if not universal_ids:
        raise ValueError(
            "No marker was detected in all cameras. "
            "Run with --find to see which markers were found in each file."
        )

    # Reference = camera with the smallest average appearance time for universal markers
    # (it started recording most recently)
    def avg_marker_time(name: str) -> float:
        return sum(id_to_time[name][mid] for mid in universal_ids) / len(universal_ids)

    reference = min(names, key=avg_marker_time)

    # Compute prepend for each camera
    offsets: dict[str, dict] = {}
    for name in names:
        if name == reference:
            offsets[name] = {
                "prepend_seconds": 0.0,
                "marker_count": len(detections[name]),
            }
            continue

        prepend_estimates = [
            id_to_time[name][mid] - id_to_time[reference][mid]
            for mid in universal_ids
        ]
        prepend = float(median(prepend_estimates))
        offsets[name] = {
            "prepend_seconds": max(0.0, prepend),
            "marker_count": len(detections[name]),
        }

    n_universal = len(universal_ids)
    confidence = "high" if n_universal >= 3 else "medium" if n_universal == 2 else "low"

    return {
        "reference": reference,
        "universal_marker_ids": sorted(universal_ids),
        "confidence": confidence,
        "offsets": offsets,
    }


# ---------------------------------------------------------------------------
# Find-mode report
# ---------------------------------------------------------------------------

def build_find_report(
    detections: dict[str, list[tuple[float, int]]],
    session_log: Optional[dict],
) -> dict:
    """Build a marker presence table across all videos."""
    names = list(detections.keys())

    # All marker IDs found in any file
    all_ids: set[int] = set()
    id_to_time: dict[str, dict[int, float]] = {}
    for name, bursts in detections.items():
        d = {mid: t for t, mid in bursts}
        id_to_time[name] = d
        all_ids.update(d.keys())

    rows = []
    for mid in sorted(all_ids):
        times = {name: id_to_time[name].get(mid) for name in names}
        present_in = [n for n, t in times.items() if t is not None]
        row: dict = {
            "marker_id": mid,
            "times": {Path(n).name: (f"{t:.3f}s" if t is not None else None)
                      for n, t in times.items()},
            "present_in_all": len(present_in) == len(names),
        }
        if session_log:
            log_entry = next(
                (m for m in session_log.get("markers", []) if m["id"] == mid),
                None,
            )
            if log_entry:
                row["wall_clock"] = log_entry["time"]
        rows.append(row)

    return {"files": [Path(n).name for n in names], "markers": rows}


def print_find_table(report: dict) -> None:
    files = report["files"]
    col_w = max(12, max(len(f) for f in files) + 2)
    header = f"  {'Marker':>6}  " + "  ".join(f"{f:<{col_w}}" for f in files)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in report["markers"]:
        mid = row["marker_id"]
        times_str = "  ".join(
            f"{row['times'].get(f) or '—':<{col_w}}"
            for f in files
        )
        universal = " ✓" if row["present_in_all"] else "  "
        wall = f"  {row['wall_clock']}" if "wall_clock" in row else ""
        print(f"  {mid:>6}{universal}  {times_str}{wall}")
    n_universal = sum(1 for r in report["markers"] if r["present_in_all"])
    print(f"\n  {n_universal} of {len(report['markers'])} marker(s) present in all files.")


# ---------------------------------------------------------------------------
# Video re-encoding (unchanged from original)
# ---------------------------------------------------------------------------

def prepend_blank_and_filter(
    video_path: Path,
    prepend_seconds: float,
    output_path: Path,
    metadata: dict,
    lowpass_hz: int = 16_000,
    verbose: bool = False,
) -> None:
    fps = metadata["fps"] or 30.0
    width = metadata["width"] or 1920
    height = metadata["height"] or 1080
    arate = metadata["arate"] or 48_000
    is_vfr = metadata["is_vfr"]

    min_prepend = 1.0 / fps if fps > 0 else 1.0 / 30.0
    if prepend_seconds < min_prepend:
        if verbose:
            click.echo(f"  Prepend {prepend_seconds:.3f}s < 1 frame — applying only lowpass filter")
        _apply_lowpass_only(video_path, output_path, lowpass_hz, is_vfr, verbose)
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        blank_path = tmp / "blank.mp4"
        concat_list = tmp / "concat.txt"

        if verbose:
            click.echo(f"  Generating {prepend_seconds:.3f}s blank clip …")

        _run_ffmpeg([
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=black:size={width}x{height}:rate={fps:.6f}:duration={prepend_seconds:.6f}",
            "-f", "lavfi",
            "-i", f"anullsrc=channel_layout=stereo:sample_rate={arate}:duration={prepend_seconds:.6f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "51",
            "-c:a", "aac", "-b:a", "32k",
            "-t", f"{prepend_seconds:.6f}",
            str(blank_path),
        ], verbose)

        concat_list.write_text(
            f"file '{blank_path}'\nfile '{video_path.resolve()}'\n"
        )

        if verbose:
            click.echo(f"  Concatenating and filtering → {output_path.name} …")

        v_codec = ["-c:v", "libx264", "-preset", "fast", "-vsync", "cfr"] if is_vfr else ["-c:v", "copy"]
        _run_ffmpeg([
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            *v_codec,
            "-af", f"lowpass=f={lowpass_hz}",
            "-c:a", "aac", "-b:a", "192k",
            str(output_path),
        ], verbose)


def _apply_lowpass_only(
    video_path: Path,
    output_path: Path,
    lowpass_hz: int,
    is_vfr: bool,
    verbose: bool,
) -> None:
    v_codec = ["-c:v", "libx264", "-preset", "fast", "-vsync", "cfr"] if is_vfr else ["-c:v", "copy"]
    _run_ffmpeg([
        "ffmpeg", "-y", "-i", str(video_path),
        *v_codec,
        "-af", f"lowpass=f={lowpass_hz}",
        "-c:a", "aac", "-b:a", "192k",
        str(output_path),
    ], verbose)


def _run_ffmpeg(cmd: list[str], verbose: bool) -> None:
    result = subprocess.run(cmd, capture_output=not verbose, text=False)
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
    help="Base FSK frequency used during marker generation (Hz).",
)
@click.option(
    "--fsk-shift", default=DEFAULT_FSK_SHIFT, show_default=True,
    help="FSK frequency shift used during marker generation (Hz).",
)
@click.option(
    "--sample-rate", default=DEFAULT_SAMPLE_RATE, show_default=True,
    help="Sample rate for audio analysis (Hz).",
)
@click.option(
    "--session-log", default=None, type=click.Path(exists=True, path_type=Path),
    help="Optional cheepsync_*.json session log to annotate report with wall-clock times.",
)
@click.option(
    "--find", "find_only", is_flag=True,
    help="Detect and report markers only; do not re-encode video.",
)
@click.option(
    "--output-dir", default=".", show_default=True, type=click.Path(path_type=Path),
    help="Directory for re-encoded output files.",
)
@click.option(
    "--json-out", default="offsets.json", show_default=True,
    help="Filename for JSON report (written to --output-dir).",
)
@click.option(
    "--lowpass-hz", default=16_000, show_default=True,
    help="Low-pass filter cutoff for output audio (Hz).",
)
@click.option(
    "--threshold", default=3.0, show_default=True,
    help=(
        "Absolute detection threshold factor (noise_floor × factor). "
        "Lower values catch more markers in noisy environments; higher values "
        "reduce false-positive candidates (gap check handles most FP anyway)."
    ),
)
@click.option(
    "--rise", default=2.0, show_default=True,
    help=(
        "Rising-edge factor: onset must be this many times louder than the "
        "preceding 20ms. Lower for noisy environments (rink, outdoors). "
        "Raise only if camera electronics noise causes false positives."
    ),
)
@click.option(
    "--gap-ratio", default=0.6, show_default=True,
    help=(
        "Max gap/sync RMS ratio for structural validation. After the 30ms sync "
        "pulse there must be a silent 10ms gap; this sets how silent. "
        "0.6 = gap energy < 60%% of sync pulse. Raise for very loud environments."
    ),
)
@click.option("--debug", is_flag=True,
    help="Print per-candidate validation pass/fail reasons (very verbose).")
@click.option("--verbose", is_flag=True)
def main(
    videos: tuple[Path, ...],
    base_freq: float,
    fsk_shift: float,
    sample_rate: int,
    session_log: Optional[Path],
    find_only: bool,
    output_dir: Path,
    json_out: str,
    lowpass_hz: int,
    threshold: float,
    rise: float,
    gap_ratio: float,
    debug: bool,
    verbose: bool,
) -> None:
    """Align multiple videos using embedded FSK slate markers.

    \b
    Modes:
        --find          Show detected markers per file; no re-encoding.
        (default)       Compute offsets and prepend blank video to align.

    \b
    Example:
        cheepsync-sync cam_a.mp4 cam_b.mp4 --find
        cheepsync-sync cam_a.mp4 cam_b.mp4 --output-dir ./synced

    \b
    Troubleshooting false positives (too many markers detected):
        1. Add --debug to see why each candidate passes or fails validation.
        2. Try --rise 8 or higher to require a sharper onset edge.
        3. Try --threshold 10 to raise the absolute energy floor.
        4. If your camera has electronics noise near 18kHz, try a different
           --base-freq (e.g. 17000 or 19000) to avoid the noise band.

    \b
    Troubleshooting missed markers (0 markers detected):
        1. Confirm the tone is audible in your recording: open in Audacity,
           view spectrogram in the 15–21kHz band, look for a short bright stripe.
        2. Reduce --rise (e.g. 2.0) or --threshold (e.g. 3.0).
        3. Check --base-freq matches what cheepsync-mark used.
    """
    if not find_only:
        _require_ffmpeg()

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load optional session log
    log_data: Optional[dict] = None
    if session_log:
        log_data = json.loads(session_log.read_text())
        click.echo(
            f"Session log: {session_log.name}  "
            f"({len(log_data.get('markers', []))} markers logged)"
        )

    # -----------------------------------------------------------------------
    # Detect markers in each video
    # -----------------------------------------------------------------------
    detections: dict[str, list[tuple[float, int]]] = {}
    metadatas: dict[str, dict] = {}

    for video in videos:
        video = video.resolve()
        click.echo(f"Analysing {video.name} …")

        if not find_only:
            meta = get_video_metadata(video)
            metadatas[str(video)] = meta
            if verbose:
                click.echo(
                    f"  {meta['width']}x{meta['height']} @ {meta['fps']:.2f}fps"
                    f"{'  VFR' if meta['is_vfr'] else ''}  "
                    f"duration={meta['duration']:.1f}s"
                )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            audio = extract_audio_to_numpy(video, sample_rate)
            markers = analyze_audio(
                audio,
                sample_rate=sample_rate,
                base_freq=base_freq,
                fsk_shift=fsk_shift,
                threshold_factor=threshold,
                rise_factor=rise,
                max_gap_ratio=gap_ratio,
                debug=debug,
            )

        for w in caught:
            click.echo(f"  Warning: {w.message}", err=True)

        if not markers:
            click.echo(
                f"  Warning: no markers detected in {video.name}. "
                "Check --base-freq or try adjusting --threshold.",
                err=True,
            )
        else:
            ids = [mid for _, mid in markers]
            click.echo(f"  Found {len(markers)} marker(s): IDs {ids}")

        detections[str(video)] = markers

    # -----------------------------------------------------------------------
    # --find mode: print table and write JSON, then exit
    # -----------------------------------------------------------------------
    if find_only:
        report = build_find_report(detections, log_data)
        print()
        print_find_table(report)
        json_path = output_dir / json_out
        json_path.write_text(json.dumps(report, indent=2))
        click.echo(f"\nReport written to {json_path}")
        return

    # -----------------------------------------------------------------------
    # Compute offsets
    # -----------------------------------------------------------------------
    click.echo("\nComputing sync offsets …")
    try:
        offset_report = compute_sync_offsets(detections)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    confidence = offset_report["confidence"]
    ref = Path(offset_report["reference"]).name
    universal = offset_report["universal_marker_ids"]
    click.echo(
        f"Reference camera: {ref}  |  confidence: {confidence}  |  "
        f"universal markers: {universal}"
    )
    if confidence == "low":
        click.echo(
            "Warning: only 1 common marker found. "
            "Press the button more than once during future shoots for redundancy.",
            err=True,
        )

    for path_str, info in offset_report["offsets"].items():
        click.echo(f"  {Path(path_str).name}:  prepend {info['prepend_seconds']:.3f}s")

    # Write JSON report
    json_path = output_dir / json_out
    portable = dict(offset_report)
    portable["offsets"] = {Path(k).name: v for k, v in offset_report["offsets"].items()}
    portable["reference"] = Path(offset_report["reference"]).name
    if log_data:
        portable["session_log"] = session_log.name  # type: ignore[union-attr]
    json_path.write_text(json.dumps(portable, indent=2))
    click.echo(f"\nOffset report written to {json_path}")

    # -----------------------------------------------------------------------
    # Re-encode
    # -----------------------------------------------------------------------
    click.echo("\nRe-encoding …")
    for path_str, info in offset_report["offsets"].items():
        video_path = Path(path_str)
        prepend = info["prepend_seconds"]
        out_path = output_dir / f"{video_path.stem}_synced{video_path.suffix or '.mp4'}"
        click.echo(f"  {video_path.name} → {out_path.name}  (prepend {prepend:.3f}s)")
        try:
            prepend_blank_and_filter(
                video_path=video_path,
                prepend_seconds=prepend,
                output_path=out_path,
                metadata=metadatas[path_str],
                lowpass_hz=lowpass_hz,
                verbose=verbose,
            )
        except RuntimeError as e:
            click.echo(f"  Error: {e}", err=True)
            sys.exit(1)

    click.echo("\nDone. Load the *_synced files into your editor and align by start time.")
