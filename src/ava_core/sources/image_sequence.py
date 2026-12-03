"""Normalized lossless PNG frame-sequence source for deterministic replay."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from ava_core.contracts.models import Frame, RecordingManifest
from ava_core.hashing import sha256_file
from ava_core.sources.base import LoadedFrame


class ImageSequenceSource:
    """Loads a normalized PNG sequence + manifest.json with SHA-256 verification."""

    def __init__(self, manifest_path: str | Path, verify_hashes: bool = True) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.base_dir = self.manifest_path.parent
        self.verify_hashes = verify_hashes
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.manifest = RecordingManifest.model_validate(raw)

    @property
    def recording_id(self) -> str:
        return self.manifest.recording_id

    @property
    def duration_ms(self) -> int:
        return self.manifest.duration_ms

    def __len__(self) -> int:
        return len(self.manifest.frames)

    def frames(self) -> Iterator[LoadedFrame]:
        for entry in self.manifest.frames:
            img_path = self.base_dir / entry.file_name
            if not img_path.exists():
                raise FileNotFoundError(f"Missing frame file referenced by manifest: {img_path}")

            actual_sha = sha256_file(img_path)
            if self.verify_hashes and actual_sha != entry.image_sha256:
                raise ValueError(
                    f"Frame hash mismatch for {img_path.name}: "
                    f"expected {entry.image_sha256}, got {actual_sha}"
                )

            with Image.open(img_path) as pil_img:
                rgb_img = pil_img.convert("RGB")
                arr = np.asarray(rgb_img, dtype=np.uint8)

            h, w = arr.shape[:2]
            if w != entry.width or h != entry.height:
                raise ValueError(
                    f"Frame dimension mismatch for {img_path.name}: "
                    f"manifest=({entry.width}x{entry.height}), actual=({w}x{h})"
                )

            frame = Frame(
                frame_id=f"{self.manifest.recording_id}:f{entry.source_frame_index:06d}",
                recording_id=self.manifest.recording_id,
                source_id=self.manifest.source_id,
                domain=self.manifest.domain,
                source_frame_index=entry.source_frame_index,
                timestamp_relative_ms=entry.timestamp_relative_ms,
                timestamp_monotonic_ms=entry.timestamp_monotonic_ms,
                width=w,
                height=h,
                pixel_format=entry.pixel_format,
                image_ref=str(img_path.relative_to(self.base_dir)).replace("\\", "/"),
                image_sha256=actual_sha,
                source_metadata={
                    "decoder_name_version": self.manifest.decoder_name_version,
                    "sampling_rule": self.manifest.sampling_rule,
                    "color_conversion": self.manifest.color_conversion,
                    "source_video_sha256": self.manifest.source_video_sha256,
                },
            )
            yield LoadedFrame(frame=frame, image=arr)
