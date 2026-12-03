"""Windows platform CLI: hardware probe, window listing, recording, video normalization, labeling."""

from __future__ import annotations

import argparse
import json

from ava_core.contracts.models import NormalizedBox
from ava_platform.windows.hardware_probe import run_hardware_probe, save_hardware_probe
from ava_platform.windows.labeler import launch_labeler
from ava_platform.windows.live_capture import list_visible_windows
from ava_platform.windows.recorder import record_window_to_dataset
from ava_platform.windows.video_normalizer import normalize_video_to_dataset


def _parse_masks(raw_masks: list[str] | None) -> list[NormalizedBox]:
    boxes: list[NormalizedBox] = []
    for item in raw_masks or []:
        parts = [float(x.strip()) for x in item.split(",")]
        if len(parts) != 4:
            raise ValueError(f"Mask box must be x1,y1,x2,y2 (got {item!r})")
        boxes.append(NormalizedBox(x1=parts[0], y1=parts[1], x2=parts[2], y2=parts[3]))
    return boxes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ava-win", description="AVA Phase-2 Windows platform utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Probe local GPU VRAM, RAM, CPU, and inference runtimes")
    p_probe.add_argument("--out", default=None, help="Optional JSON output path")

    sub.add_parser("list-windows", help="List visible desktop windows available for capture")

    p_rec = sub.add_parser("record", help="Record a desktop window into normalized PNGs + manifest.json")
    p_rec.add_argument("--window", required=True, help="Case-insensitive window title substring")
    p_rec.add_argument("--recording-id", required=True)
    p_rec.add_argument("--out", required=True, help="Target dataset folder under datasets/")
    p_rec.add_argument("--domain", default="game_screen", choices=["game_screen", "real_video", "other"])
    p_rec.add_argument("--fps", type=float, default=2.0)
    p_rec.add_argument("--duration", type=float, default=120.0, help="Recording duration in seconds")
    p_rec.add_argument("--max-width", type=int, default=960)
    p_rec.add_argument("--mask", action="append", help="Privacy mask normalized box x1,y1,x2,y2 (repeatable)")

    p_vid = sub.add_parser("normalize-video", help="Convert MP4/MOV/MKV video into normalized PNGs + manifest.json")
    p_vid.add_argument("--video", required=True)
    p_vid.add_argument("--recording-id", required=True)
    p_vid.add_argument("--out", required=True)
    p_vid.add_argument("--domain", default="real_video", choices=["game_screen", "real_video", "other"])
    p_vid.add_argument("--fps", type=float, default=2.0)
    p_vid.add_argument("--max-width", type=int, default=960)
    p_vid.add_argument("--mask", action="append", help="Privacy mask normalized box x1,y1,x2,y2 (repeatable)")

    p_lbl = sub.add_parser("label", help="Launch keyboard-shortcut labeling window on a manifest.json")
    p_lbl.add_argument("--manifest", required=True)
    p_lbl.add_argument("--out", default=None)
    p_lbl.add_argument("--coverage", default="sparse", choices=["sparse", "exhaustive"])

    args = parser.parse_args(argv)

    if args.command == "probe":
        rep = save_hardware_probe(args.out) if args.out else run_hardware_probe()
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "list-windows":
        for w in list_visible_windows():
            print(f"hwnd={w.hwnd}  {w.width}x{w.height}  {w.title}")
        return 0

    if args.command == "record":
        record_window_to_dataset(
            window_title=args.window,
            out_dir=args.out,
            recording_id=args.recording_id,
            domain=args.domain,
            fps=args.fps,
            duration_s=args.duration,
            max_width=args.max_width,
            mask_boxes=_parse_masks(args.mask),
        )
        return 0

    if args.command == "normalize-video":
        normalize_video_to_dataset(
            video_path=args.video,
            out_dir=args.out,
            recording_id=args.recording_id,
            domain=args.domain,
            fps=args.fps,
            max_width=args.max_width,
            mask_boxes=_parse_masks(args.mask),
        )
        return 0

    if args.command == "label":
        launch_labeler(args.manifest, out_annotations_path=args.out, coverage=args.coverage)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
