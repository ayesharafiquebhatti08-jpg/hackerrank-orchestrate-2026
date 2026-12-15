"""Video frame extraction with FFmpeg, plus timestamp planning.

Frames are what a vision model "watches". We pick timestamps that matter:
  * the start and middle of every reported video segment for the ad
    (so a claim can cite the same window as video_segment_metrics), and
  * evenly spaced frames across the whole video,
then cap the total. Each frame is labeled with its time ("00:03.5") measured
from the start of the original video file, the same reference the dataset uses.

FFmpeg is located on PATH, then in the winget package folder (winget installs
it there and only adds a PATH link for new shells). Extracted frames are cached
by the video's content hash, so each frame is decoded at most once.
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
import struct
import subprocess
from pathlib import Path

from .cache import DEFAULT_CACHE_DIR, file_sha256


class FFmpegUnavailable(RuntimeError):
    pass


def find_tool(name: str) -> str | None:
    exe = shutil.which(name)
    if exe:
        return exe
    local = os.environ.get("LOCALAPPDATA")
    if local:
        hits = glob.glob(os.path.join(local, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "**", "bin", name + ".exe"),
                         recursive=True)
        if hits:
            return sorted(hits)[-1]
    return None


def ffmpeg_available() -> bool:
    return find_tool("ffmpeg") is not None


def label(seconds: float) -> str:
    """00:03 for whole seconds, 00:03.5 otherwise (minutes:seconds)."""
    m, s = divmod(round(seconds, 1), 60)
    return f"{int(m):02d}:{int(s):02d}" if float(s).is_integer() else f"{int(m):02d}:{s:04.1f}"


def mp4_duration(path: Path) -> float | None:
    """Duration from the MP4 'mvhd' header (no FFmpeg needed)."""
    data = Path(path).read_bytes()
    i = data.find(b"mvhd")
    if i < 0:
        return None
    if data[i + 4] == 1:
        scale, dur = struct.unpack(">IQ", data[i + 24:i + 36])
    else:
        scale, dur = struct.unpack(">II", data[i + 16:i + 24])
    return dur / scale if scale else None


def video_duration(path: Path) -> float | None:
    probe = find_tool("ffprobe")
    if probe:
        out = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                             capture_output=True, text=True, timeout=60)
        try:
            return float(json.loads(out.stdout)["format"]["duration"])
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    return mp4_duration(path)


def plan_timestamps(duration: float, segments_ms: list[tuple[int, int]] | None = None,
                    every_s: float = 3.0, max_frames: int = 10) -> list[float]:
    """Timestamps (seconds) to sample, segment-aware, deduplicated and capped."""
    duration = max(duration or 0.0, 0.1)
    # Stay a quarter second inside the end: seeking to the very end yields no frame.
    end = max(math.floor((duration - 0.25) * 10) / 10, 0.0)
    must = set()
    for a, b in segments_ms or []:
        a_s, b_s = a / 1000, min(b / 1000, end)
        if a_s <= end:
            must.add(round(min(a_s + 0.2, end), 1))           # just inside the window start
            must.add(round((a_s + b_s) / 2, 1))               # window middle
    grid = {round(min(t, end), 1) for t in [i * every_s for i in range(int(duration // every_s) + 1)]}
    grid.add(round(end, 1))
    chosen = sorted(must)
    for t in sorted(grid):                                    # fill with evenly spaced frames
        if len(chosen) >= max_frames:
            break
        if all(abs(t - c) >= 0.75 for c in chosen):
            chosen.append(t)
    return sorted(chosen)[:max_frames] if len(chosen) > max_frames else sorted(chosen)


def extract_frames(video: Path, timestamps: list[float], cache_root: Path = DEFAULT_CACHE_DIR,
                   width: int = 768) -> list[dict]:
    """Extract one JPEG per timestamp. Returns [{"t": s, "ref": "00:03", "path": Path}]."""
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        raise FFmpegUnavailable("ffmpeg not found on PATH or in the winget package folder")
    out_dir = Path(cache_root) / "frames" / file_sha256(video)[:16] / f"w{width}"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for t in timestamps:
        out = out_dir / f"t{int(round(t * 1000)):07d}.jpg"
        if not out.exists():
            tmp = out.with_suffix(".part.jpg")
            # Some videos use limited-range YUV, which the JPEG encoder rejects; convert to full range first.
            proc = subprocess.run([ffmpeg, "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                                   "-vf", f"scale={width}:-2:out_range=full,format=yuvj420p", "-q:v", "3", str(tmp)],
                                  capture_output=True, text=True, timeout=120)
            if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                frames.append({"t": t, "ref": label(t), "path": None, "error": proc.stderr.strip()[-200:]})
                continue
            os.replace(tmp, out)
        frames.append({"t": t, "ref": label(t), "path": out})
    return frames
