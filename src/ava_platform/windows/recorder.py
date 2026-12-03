"""Records a LiveWindowSource directly into a normalized PNG sequence + manifest.json."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from ava_core.contracts.models import DomainType, ManifestFrameEntry, NormalizedBox, RecordingManifest
from ava_core.hashing import sha256_file
from ava_core.perception.masking import PrivacyMask
from ava_platform.windows.live_capture import LiveWindowSource


def record_window_to_dataset(
    window_title: str,
    out_dir: str | Path,
    recording_id: str,
    domain: DomainType = "game_screen",
    fps: float = 2.0,
    duration_s: float = 120.0,
    max_width: int | None = 960,
    mask_boxes: list[NormalizedBox] | None = None,
) -> Path:
    """Capture a Windows desktop window and write normalized PNGs + manifest.json."""
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    privacy_mask = PrivacyMask(mask_boxes)
    source = LiveWindowSource(
        window_title=window_title,
        recording_id=recording_id,
        domain=domain,
        fps=fps,
        duration_s=duration_s,
        max_width=max_width,
        privacy_mask=privacy_mask,
    )

    entries: list[ManifestFrameEntry] = []
    print(
        f"Recording window {source.window.title!r} -> {target_dir} "
        f"(fps={fps}, duration={duration_s}s, max_width={max_width}). Press Ctrl+C to stop early.",
        flush=True,
    )
    try:
        for loaded in source.frames():
            f = loaded.frame
            fname = f"frame_{f.source_frame_index:06d}.png"
            fpath = target_dir / fname
            Image.fromarray(loaded.image, mode="RGB").save(fpath, format="PNG")
            file_sha = sha256_file(fpath)
            entries.append(
                ManifestFrameEntry(
                    source_frame_index=f.source_frame_index,
                    timestamp_relative_ms=f.timestamp_relative_ms,
                    timestamp_monotonic_ms=f.timestamp_monotonic_ms,
                    file_name=fname,
                    width=f.width,
                    height=f.height,
                    image_sha256=file_sha,
                    pixel_format="RGB",
                )
            )
            if (f.source_frame_index + 1) % max(1, int(round(fps * 5))) == 0:
                print(
                    f"  captured {f.source_frame_index + 1} frames ({f.timestamp_relative_ms / 1000:.1f}s)...",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("Recording stopped early by user (Ctrl+C).", flush=True)

    if not entries:
        raise RuntimeError("No frames were captured during recording.")

    manifest = RecordingManifest(
        recording_id=recording_id,
        domain=domain,
        source_id=f"win32_window:{source.window.title}",
        source_video_sha256=None,
        decoder_name_version="win32_printwindow_rgb_v1",
        sampling_rule=f"live_window_{fps}fps_maxw{max_width}",
        color_conversion="BGRA_to_RGB_bilinear_resize",
        duration_ms=max(1, entries[-1].timestamp_relative_ms),
        frames=entries,
    )
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved {len(entries)} frames + manifest -> {manifest_path}", flush=True)
    return manifest_path
