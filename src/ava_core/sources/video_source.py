"""Optional VideoFrameSource adapter (isolated from Phase-1 headless regression)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ava_core.contracts.models import DomainType, Frame
from ava_core.hashing import sha256_bytes, sha256_file
from ava_core.sources.base import LoadedFrame


class VideoFrameSource:
    """Optional video file decoder using OpenCV (`pip install -e '.[video]'`).

    Per v0.2 Revision 3, Codex headless regression MUST use normalized PNG
    sequences via ImageSequenceSource rather than raw video decoding.
    """

    def __init__(
        self,
        video_path: str | Path,
        recording_id: str,
        domain: DomainType = "real_video",
        sample_every_n: int = 1,
    ) -> None:
        if sample_every_n < 1:
            raise ValueError("sample_every_n must be >= 1")
        self.video_path = Path(video_path).resolve()
        self._recording_id = recording_id
        self.domain = domain
        self.sample_every_n = sample_every_n
        self._duration_ms = 0

    @property
    def recording_id(self) -> str:
        return self._recording_id

    @property
    def duration_ms(self) -> int:
        return self._duration_ms

    def frames(self) -> Iterator[LoadedFrame]:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "VideoFrameSource requires optional [video] dependencies: "
                "install with `pip install -e '.[video]'`"
            ) from exc

        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        video_sha = sha256_file(self.video_path)
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.video_path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if fps > 0 and frame_count > 0:
                self._duration_ms = int((frame_count / fps) * 1000)

            raw_idx = 0
            out_idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if raw_idx % self.sample_every_n == 0:
                    rgb = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
                    h, w = rgb.shape[:2]
                    ts_ms = int(round((raw_idx / fps) * 1000)) if fps > 0 else raw_idx * 33
                    frame = Frame(
                        frame_id=f"{self._recording_id}:f{out_idx:06d}",
                        recording_id=self._recording_id,
                        source_id="video_file",
                        domain=self.domain,
                        source_frame_index=out_idx,
                        timestamp_relative_ms=ts_ms,
                        width=w,
                        height=h,
                        pixel_format="RGB",
                        image_ref=f"{self.video_path.name}#frame={raw_idx}",
                        image_sha256=sha256_bytes(rgb.tobytes()),
                        source_metadata={
                            "decoder_name_version": f"opencv-{cv2.__version__}",
                            "sampling_rule": f"every_{self.sample_every_n}_frames",
                            "source_video_sha256": video_sha,
                            "fps": fps,
                        },
                    )
                    yield LoadedFrame(frame=frame, image=rgb)
                    out_idx += 1
                raw_idx += 1
        finally:
            cap.release()
