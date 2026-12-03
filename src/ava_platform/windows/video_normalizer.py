"""Normalize raw MP4/MOV/MKV video into lossless PNG sequence + manifest.json."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image

from ava_core.contracts.models import DomainType, ManifestFrameEntry, NormalizedBox, RecordingManifest
from ava_core.hashing import sha256_file
from ava_core.perception.masking import PrivacyMask


def _normalize_with_ffmpeg(
    video_path: Path,
    out_dir: Path,
    fps: float,
    max_width: int | None,
) -> tuple[str, list[Path]]:
    ver_line = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0].strip()
    vf_parts = [f"fps={fps}"]
    if max_width is not None:
        vf_parts.append(f"scale='min({max_width},iw)':-2")
    vf = ",".join(vf_parts)
    pattern = str(out_dir / "raw_%06d.png")
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(video_path), "-vf", vf, pattern],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    files = sorted(out_dir.glob("raw_*.png"))
    return ver_line, files


def _normalize_with_opencv(
    video_path: Path,
    out_dir: Path,
    fps: float,
    max_width: int | None,
) -> tuple[str, list[tuple[int, Path]]]:
    import cv2  # type: ignore[import-not-found]
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(src_fps / fps)))
    out: list[tuple[int, Path]] = []
    raw_idx = 0
    saved_idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if raw_idx % step == 0:
                rgb = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
                pil_img = Image.fromarray(rgb, mode="RGB")
                if max_width is not None and pil_img.width > max_width:
                    new_h = max(1, int(round(pil_img.height * (max_width / float(pil_img.width)))))
                    pil_img = pil_img.resize((max_width, new_h), Image.Resampling.BILINEAR)
                fpath = out_dir / f"frame_{saved_idx:06d}.png"
                pil_img.save(fpath, format="PNG")
                ts_ms = int(round((raw_idx / src_fps) * 1000.0)) if src_fps > 0 else int(round(saved_idx * (1000.0 / fps)))
                out.append((ts_ms, fpath))
                saved_idx += 1
            raw_idx += 1
    finally:
        cap.release()
    return f"opencv-{cv2.__version__}", out


def normalize_video_to_dataset(
    video_path: str | Path,
    out_dir: str | Path,
    recording_id: str,
    domain: DomainType = "real_video",
    fps: float = 2.0,
    max_width: int | None = 960,
    mask_boxes: list[NormalizedBox] | None = None,
) -> Path:
    """Convert any local MP4/MOV/MKV video into a deterministic PNG sequence + manifest.json."""
    src = Path(video_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    video_sha = sha256_file(src)
    privacy_mask = PrivacyMask(mask_boxes)
    entries: list[ManifestFrameEntry] = []

    if shutil.which("ffmpeg"):
        decoder_ver, raw_files = _normalize_with_ffmpeg(src, target_dir, fps=fps, max_width=max_width)
        for idx, raw_file in enumerate(raw_files):
            final_name = f"frame_{idx:06d}.png"
            final_path = target_dir / final_name
            with Image.open(raw_file) as im:
                rgb_im = im.convert("RGB")
                if privacy_mask.active:
                    import numpy as np

                    arr = privacy_mask.apply(np.asarray(rgb_im, dtype=np.uint8))
                    rgb_im = Image.fromarray(arr, mode="RGB")
                rgb_im.save(final_path, format="PNG")
                w, h = rgb_im.size
            raw_file.unlink(missing_ok=True)
            ts_ms = int(round(idx * (1000.0 / fps)))
            entries.append(
                ManifestFrameEntry(
                    source_frame_index=idx,
                    timestamp_relative_ms=ts_ms,
                    file_name=final_name,
                    width=w,
                    height=h,
                    image_sha256=sha256_file(final_path),
                    pixel_format="RGB",
                )
            )
    else:
        try:
            decoder_ver, pairs = _normalize_with_opencv(src, target_dir, fps=fps, max_width=max_width)
        except ImportError as exc:
            raise RuntimeError(
                "Video normalization requires either `ffmpeg` on PATH or `pip install -e '.[video]'` (opencv-python-headless)."
            ) from exc
        for idx, (ts_ms, fpath) in enumerate(pairs):
            with Image.open(fpath) as im:
                rgb_im = im.convert("RGB")
                if privacy_mask.active:
                    import numpy as np

                    arr = privacy_mask.apply(np.asarray(rgb_im, dtype=np.uint8))
                    rgb_im = Image.fromarray(arr, mode="RGB")
                    rgb_im.save(fpath, format="PNG")
                w, h = rgb_im.size
            entries.append(
                ManifestFrameEntry(
                    source_frame_index=idx,
                    timestamp_relative_ms=ts_ms,
                    file_name=fpath.name,
                    width=w,
                    height=h,
                    image_sha256=sha256_file(fpath),
                    pixel_format="RGB",
                )
            )

    if not entries:
        raise RuntimeError(f"Decoded zero frames from video: {src}")

    manifest = RecordingManifest(
        recording_id=recording_id,
        domain=domain,
        source_id=f"video_file:{src.name}",
        source_video_sha256=video_sha,
        decoder_name_version=decoder_ver,
        sampling_rule=f"normalized_video_{fps}fps_maxw{max_width}",
        color_conversion="RGB",
        duration_ms=max(1, entries[-1].timestamp_relative_ms),
        frames=entries,
    )
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    print(f"Normalized {len(entries)} frames from {src.name} -> {manifest_path}", flush=True)
    return manifest_path
