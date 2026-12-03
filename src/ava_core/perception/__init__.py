"""Local perception utilities: privacy masking, ROI helpers, and trigger policies."""

from ava_core.perception.masking import PrivacyMask, crop_normalized_box
from ava_core.perception.triggers import (
    AdaptiveAttentionTrigger,
    FixedIntervalTrigger,
    NoiseTolerantMotionTrigger,
    PixelDiffStabilityTrigger,
    TriggerPolicy,
    TriggerResult,
    build_trigger_policy,
)

__all__ = [
    "AdaptiveAttentionTrigger",
    "FixedIntervalTrigger",
    "NoiseTolerantMotionTrigger",
    "PixelDiffStabilityTrigger",
    "PrivacyMask",
    "TriggerPolicy",
    "TriggerResult",
    "build_trigger_policy",
    "crop_normalized_box",
]
