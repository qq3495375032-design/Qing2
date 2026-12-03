"""Minimal zero-extra-dependency Tkinter keyboard-shortcut labeling tool for AVA datasets."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog

from PIL import Image, ImageTk

from ava_core.contracts.models import (
    Annotation,
    AnnotationCoverageMode,
    DatasetAnnotationBundle,
    RecordingManifest,
    SpatialMatchRule,
)


def launch_labeler(
    manifest_path: str | Path,
    out_annotations_path: str | Path | None = None,
    coverage: AnnotationCoverageMode = "sparse",
) -> None:
    """Open an interactive keyboard-shortcut window to create sparse/exhaustive annotations.json.

    Shortcuts:
      Left / A  : previous frame          Right / D : next frame
      Space     : play / pause (2 FPS)    [         : mark window start
      ]         : mark window end         1         : add POSITIVE state_change
      2         : add POSITIVE motion     3         : add NEGATIVE noise/animation/flicker
      4         : add NEGATIVE silent     U         : undo last annotation
      S         : save annotations.json   Q         : quit
    """
    mpath = Path(manifest_path).resolve()
    base_dir = mpath.parent
    manifest = RecordingManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
    ann_path = Path(out_annotations_path).resolve() if out_annotations_path else (base_dir / "annotations.json")

    annotations: list[Annotation] = []
    if ann_path.exists():
        existing = DatasetAnnotationBundle.model_validate(json.loads(ann_path.read_text(encoding="utf-8")))
        annotations = list(existing.annotations)

    state = {
        "idx": 0,
        "playing": False,
        "mark_start": None,
        "mark_end": None,
        "photo": None,
    }

    root = tk.Tk()
    root.title(f"AVA Labeler — {manifest.recording_id} ({len(manifest.frames)} frames)")
    root.geometry("1040x720")

    img_label = tk.Label(root, bg="#111111")
    img_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

    info_var = tk.StringVar()
    info_bar = tk.Label(root, textvariable=info_var, font=("Consolas", 11), anchor="w", justify="left")
    info_bar.pack(fill=tk.X, padx=10, pady=2)

    help_text = (
        "Shortcuts: [A/Left]=Prev  [D/Right]=Next  [Space]=Play/Pause  "
        "[[]=Mark Start  []]=Mark End  [1]=Pos:state_change  [2]=Pos:motion  "
        "[3]=Neg:noise/flicker  [4]=Neg:silent  [U]=Undo  [S]=Save  [Q]=Quit"
    )
    tk.Label(root, text=help_text, font=("Consolas", 9), fg="#444444").pack(fill=tk.X, padx=10, pady=4)

    def render() -> None:
        entry = manifest.frames[state["idx"]]
        with Image.open(base_dir / entry.file_name) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((980, 560))
            photo = ImageTk.PhotoImage(rgb)
        state["photo"] = photo
        img_label.configure(image=photo)
        info_var.set(
            f"Frame {state['idx'] + 1}/{len(manifest.frames)} (idx={entry.source_frame_index}) | "
            f"ts={entry.timestamp_relative_ms} ms | "
            f"Mark=[{state['mark_start']} .. {state['mark_end']}] | "
            f"Annotations={len(annotations)} (Pos={sum(a.expected_detection for a in annotations)}, "
            f"Neg={sum(not a.expected_detection for a in annotations)})"
        )

    def step(delta: int) -> None:
        state["idx"] = max(0, min(len(manifest.frames) - 1, state["idx"] + delta))
        render()

    def tick_play() -> None:
        if not state["playing"]:
            return
        if state["idx"] < len(manifest.frames) - 1:
            step(1)
            root.after(450, tick_play)
        else:
            state["playing"] = False

    def toggle_play(_ev=None) -> None:
        state["playing"] = not state["playing"]
        if state["playing"]:
            tick_play()

    def mark_start(_ev=None) -> None:
        state["mark_start"] = state["idx"]
        render()

    def mark_end(_ev=None) -> None:
        state["mark_end"] = state["idx"]
        render()

    def add_annotation(event_type: str, expected: bool) -> None:
        s = state["mark_start"] if state["mark_start"] is not None else state["idx"]
        e = state["mark_end"] if state["mark_end"] is not None else state["idx"]
        if e < s:
            s, e = e, s
        f_start = manifest.frames[s]
        f_end = manifest.frames[e]
        prefix = "pos" if expected else "neg"
        ann_id = f"{manifest.recording_id}_{prefix}_{len(annotations) + 1:03d}"
        summary = simpledialog.askstring(
            "Optional Summary",
            f"Summary for {ann_id} ({event_type}, frames {s}..{e}):",
            parent=root,
        )
        annotations.append(
            Annotation(
                annotation_id=ann_id,
                recording_id=manifest.recording_id,
                domain=manifest.domain,
                annotator_source="human_labeler_v1",
                frame_start=f_start.source_frame_index,
                frame_end=f_end.source_frame_index,
                timestamp_start_ms=f_start.timestamp_relative_ms,
                timestamp_end_ms=f_end.timestamp_relative_ms,
                event_type=event_type,
                expected_detection=expected,
                importance="high" if expected else "low",
                ground_truth_summary=(summary or "").strip(),
            )
        )
        state["mark_start"] = None
        state["mark_end"] = None
        render()

    def undo_last(_ev=None) -> None:
        if annotations:
            annotations.pop()
            render()

    def save_bundle(_ev=None) -> None:
        bundle = DatasetAnnotationBundle(
            dataset_id=f"dataset_{manifest.recording_id}",
            dataset_version="0.2.0",
            recording_id=manifest.recording_id,
            domain=manifest.domain,
            annotation_coverage=coverage,
            temporal_tolerance_ms=500,
            spatial_match_rule=SpatialMatchRule(mode="none", threshold=0.1),
            merge_gap_ms=300,
            merge_gap_scope="annotation_protocol_only",
            annotations=annotations,
        )
        ann_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        messagebox.showinfo("Saved", f"Saved {len(annotations)} annotations to:\n{ann_path}", parent=root)

    root.bind("<Left>", lambda _e: step(-1))
    root.bind("a", lambda _e: step(-1))
    root.bind("<Right>", lambda _e: step(1))
    root.bind("d", lambda _e: step(1))
    root.bind("<space>", toggle_play)
    root.bind("[", mark_start)
    root.bind("]", mark_end)
    root.bind("1", lambda _e: add_annotation("visual_state_change", True))
    root.bind("2", lambda _e: add_annotation("object_or_motion_change", True))
    root.bind("3", lambda _e: add_annotation("noise_animation_or_flicker", False))
    root.bind("4", lambda _e: add_annotation("silent_negative_window", False))
    root.bind("u", undo_last)
    root.bind("s", save_bundle)
    root.bind("q", lambda _e: root.destroy())

    render()
    root.mainloop()
