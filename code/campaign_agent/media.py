"""Creative inspection: video metadata and frames at exact timestamps.

This module only reports what is on screen at a time offset in the linked
original file. It makes no claim about why an ad performed the way it did.
Frame extraction uses the ffmpeg binary bundled with ``imageio-ffmpeg``.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm"}
_IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def _ffmpeg() -> str:
    import imageio_ffmpeg  # imported lazily so evidence-only use needs no extra dependency

    return imageio_ffmpeg.get_ffmpeg_exe()


def resolve_media(data_dir: Path, media_path: str) -> Path:
    """Resolve a catalog media path, refusing anything outside dataset/media."""
    media_root = (data_dir / "media").resolve()
    path = (data_dir / media_path).resolve()
    if media_root not in path.parents:
        raise ValueError(f"media path escapes the media folder: {media_path}")
    if not path.is_file():
        raise FileNotFoundError(f"media file not found: {media_path}")
    return path


def is_video(path: Path) -> bool:
    return path.suffix.lower() in _VIDEO_EXT


def image_media_type(path: Path) -> str | None:
    return _IMAGE_TYPES.get(path.suffix.lower())


def video_info(path: Path) -> dict:
    proc = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, check=False)
    m = _DURATION.search(proc.stderr)
    if not m:
        raise RuntimeError(f"could not read duration of {path.name}")
    h, mnt, s = m.groups()
    seconds = int(h) * 3600 + int(mnt) * 60 + float(s)
    size = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", proc.stderr)
    return {"duration_s": round(seconds, 3),
            "width": int(size.group(1)) if size else None,
            "height": int(size.group(2)) if size else None,
            "has_audio": "Audio:" in proc.stderr}


def frame_at(path: Path, t_seconds: float, width: int = 360) -> bytes:
    """One JPEG frame at ``t_seconds`` from the start of the original file."""
    proc = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-ss", f"{t_seconds:.3f}", "-i", str(path),
         "-frames:v", "1", "-vf", f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"no frame at {t_seconds}s in {path.name}: {proc.stderr.decode(errors='ignore')[:200]}")
    return proc.stdout


def timestamps(start_s: float, end_s: float, step_s: float, duration_s: float, limit: int = 12) -> list[float]:
    """Sample times in [start, end), clamped to the file and to ``limit`` frames."""
    end_s = min(end_s, duration_s)
    if step_s <= 0 or end_s <= start_s or start_s < 0:
        raise ValueError("need 0 <= start_s < end_s and step_s > 0")
    out, t = [], start_s
    while t < end_s - 1e-6 and len(out) < limit:
        out.append(round(t, 3))
        t += step_s
    return out


def mmss(t_seconds: float) -> str:
    whole = int(t_seconds)
    frac = t_seconds - whole
    base = f"{whole // 60:02d}:{whole % 60:02d}"
    return base if frac < 0.05 else f"{base}.{int(round(frac * 10))}"
