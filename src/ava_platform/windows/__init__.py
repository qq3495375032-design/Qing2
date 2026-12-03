"""Windows platform adapters (Phase 2: hardware probe, window recorder, video normalizer, labeler)."""

from ava_platform.windows.hardware_probe import HardwareProbeReport, run_hardware_probe, save_hardware_probe

__all__ = ["HardwareProbeReport", "run_hardware_probe", "save_hardware_probe"]
