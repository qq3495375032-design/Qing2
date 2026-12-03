"""Privacy masking and static ROI helpers applied before diffing or export."""

from __future__ import annotations

import numpy as np

from ava_core.contracts.models import NormalizedBox


class PrivacyMask:
    """Applies hard privacy masks (solid fill) over normalized rectangular regions."""

    def __init__(self, regions: list[NormalizedBox] | None = None, fill_value: int = 0) -> None:
        self.regions = list(regions or [])
        self.fill_value = int(fill_value)

    @property
    def active(self) -> bool:
        return len(self.regions) > 0

    def apply(self, image: np.ndarray) -> np.ndarray:
        if not self.regions:
            return image
        masked = image.copy()
        h, w = masked.shape[:2]
        for box in self.regions:
            x1 = max(0, min(w, int(round(box.x1 * w))))
            y1 = max(0, min(h, int(round(box.y1 * h))))
            x2 = max(0, min(w, int(round(box.x2 * w))))
            y2 = max(0, min(h, int(round(box.y2 * h))))
            if x2 > x1 and y2 > y1:
                masked[y1:y2, x1:x2] = self.fill_value
        return masked


def crop_normalized_box(image: np.ndarray, box: NormalizedBox) -> np.ndarray:
    """Crop an RGB numpy image using a normalized bounding box."""
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(round(box.x1 * w))))
    y1 = max(0, min(h - 1, int(round(box.y1 * h))))
    x2 = max(x1 + 1, min(w, int(round(box.x2 * w))))
    y2 = max(y1 + 1, min(h, int(round(box.y2 * h))))
    return image[y1:y2, x1:x2].copy()
