"""Unit tests for frozen Phase-1 Pydantic contracts and OS-isolation boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from ava_core.contracts import (
    Annotation,
    Frame,
    ManifestFrameEntry,
    NormalizedBox,
    RecordingManifest,
    export_json_schemas,
)

FORBIDDEN_CORE_IMPORTS = {
    "win32gui",
    "win32ui",
    "win32con",
    "win32api",
    "pywin32",
    "mss",
    "dxcam",
    "keyring",
    "pyautogui",
}


def test_normalized_box_bounds_and_geometry() -> None:
    a = NormalizedBox(x1=0.0, y1=0.0, x2=0.5, y2=0.5)
    b = NormalizedBox(x1=0.25, y1=0.25, x2=0.75, y2=0.75)
    assert pytest.approx(a.iou(b), abs=1e-6) == 1.0 / 7.0
    assert a.center == (0.25, 0.25)
    assert pytest.approx(a.center_distance(b), abs=1e-6) == (0.25**2 + 0.25**2) ** 0.5

    with pytest.raises(ValidationError):
        NormalizedBox(x1=0.5, y1=0.0, x2=0.5, y2=0.5)


def test_frame_contract_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Frame(
            frame_id="f0",
            recording_id="rec1",
            source_id="src1",
            source_frame_index=0,
            timestamp_relative_ms=0,
            width=100,
            height=100,
            image_ref="frame_0000.png",
            image_sha256="abc",
            unexpected_field="nope",  # type: ignore[call-arg]
        )


def test_manifest_enforces_monotonic_frame_index_and_timestamp() -> None:
    with pytest.raises(ValidationError):
        RecordingManifest(
            recording_id="rec_bad",
            domain="game_screen",
            duration_ms=500,
            frames=[
                ManifestFrameEntry(
                    source_frame_index=1,
                    timestamp_relative_ms=250,
                    file_name="f1.png",
                    width=10,
                    height=10,
                    image_sha256="a",
                ),
                ManifestFrameEntry(
                    source_frame_index=0,
                    timestamp_relative_ms=500,
                    file_name="f0.png",
                    width=10,
                    height=10,
                    image_sha256="b",
                ),
            ],
        )


def test_annotation_validates_time_and_frame_ranges() -> None:
    with pytest.raises(ValidationError):
        Annotation(
            annotation_id="a1",
            recording_id="rec1",
            domain="real_video",
            frame_start=5,
            frame_end=3,
            timestamp_start_ms=1000,
            timestamp_end_ms=1200,
            event_type="object_placed",
            expected_detection=True,
        )


def test_export_json_schemas_contains_all_phase1_contracts() -> None:
    schemas = export_json_schemas()
    expected = {
        "Frame",
        "RecordingManifest",
        "Event",
        "AttentionDecision",
        "EvidencePacket",
        "ProviderRequest",
        "ProviderResponse",
        "TraceRecord",
        "Annotation",
        "DatasetAnnotationBundle",
        "EvalReport",
    }
    assert expected.issubset(set(schemas.keys()))


def test_ava_core_has_no_os_capture_or_platform_imports() -> None:
    core_root = Path(__file__).resolve().parents[2] / "src" / "ava_core"
    for py_file in core_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_CORE_IMPORTS, f"{py_file} imports forbidden {top}"
                    assert top != "ava_platform", f"{py_file} must not import ava_platform"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_CORE_IMPORTS, f"{py_file} imports forbidden {top}"
                assert top != "ava_platform", f"{py_file} must not import ava_platform"
