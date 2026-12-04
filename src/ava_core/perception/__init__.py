"""Local perception utilities: privacy masking, ROI helpers, and trigger policies."""

from ava_core.perception.fusion import FusionTrigger, ROIBudgetGuard, SceneProfile
from ava_core.perception.motion import MotionTrajectoryTrigger
from ava_core.perception.protected_roi import ProtectedMicroROISentinel
from ava_core.perception.visibility import assess_optical_quality
from ava_core.perception.masking import PrivacyMask, crop_normalized_box
from ava_core.perception.triggers import (
    AdaptiveAttentionTrigger, FixedIntervalTrigger, HybridAttentionV1Trigger,
    NoiseTolerantMotionTrigger, PixelDiffStabilityTrigger, TriggerPolicy, TriggerResult,
    build_trigger_policy,
)

__all__ = [
    "AdaptiveAttentionTrigger", "FixedIntervalTrigger", "HybridAttentionV1Trigger",
    "NoiseTolerantMotionTrigger", "PixelDiffStabilityTrigger", "PrivacyMask",
    "TriggerPolicy", "TriggerResult", "FusionTrigger", "ROIBudgetGuard", "SceneProfile",
    "MotionTrajectoryTrigger", "ProtectedMicroROISentinel", "assess_optical_quality", "build_trigger_policy", "crop_normalized_box",
]
