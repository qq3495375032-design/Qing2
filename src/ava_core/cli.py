"""Command-line interface for AVA Core Phase-1 replay, evaluation, and handoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ava_core.clock import FakeClock
from ava_core.contracts.models import EvidencePacket, export_json_schemas
from ava_core.eval.evaluator import (
    evaluate_replay,
    format_comparison_markdown,
    load_annotation_bundle,
)
from ava_core.perception.triggers import build_trigger_policy
from ava_core.providers.manual_handoff import (
    export_evidence_packet_for_review,
    import_manual_review_to_cassette,
)
from ava_core.providers.mock_provider import MockProvider
from ava_core.providers.recorded_provider import RecordedProvider
from ava_core.replay.runner import ReplayRunner
from ava_core.sources.image_sequence import ImageSequenceSource


def _build_provider(provider_name: str | None, cassette_path: str | None, clock: FakeClock):
    if not provider_name or provider_name == "none":
        return None
    if provider_name == "mock":
        return MockProvider(clock=clock)
    if provider_name == "recorded":
        if not cassette_path:
            raise ValueError("--cassette is required when --provider=recorded")
        return RecordedProvider(cassette_path)
    raise ValueError(f"Unsupported Phase-1 provider: {provider_name!r} (use none, mock, or recorded)")


def _cmd_replay(args: argparse.Namespace) -> int:
    source = ImageSequenceSource(args.manifest)
    clock = FakeClock(0)
    policy = build_trigger_policy(args.policy)
    provider = _build_provider(args.provider, args.cassette, clock)
    runner = ReplayRunner(
        policy=policy,
        clock=clock,
        provider=provider,
        seed=args.seed,
        save_foveated_crops=args.save_foveated,
    )
    result = runner.run(source=source, run_id=args.run_id, out_dir=args.out)

    summary = {
        "run_id": result.run_id,
        "recording_id": result.functional.recording_id,
        "policy_id": result.functional.policy_id,
        "config_hash": result.functional.config_hash,
        "total_frames": result.functional.total_frames,
        "triggered_events": len(result.functional.events),
        "packets": len(result.functional.packets),
        "provider_responses": len(result.functional.provider_responses),
        "trace_count": result.trace_count,
        "performance": result.performance.model_dump(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    source = ImageSequenceSource(args.manifest)
    bundle = load_annotation_bundle(args.annotations)
    clock = FakeClock(0)
    policy = build_trigger_policy(args.policy)
    runner = ReplayRunner(
        policy=policy,
        clock=clock,
        seed=args.seed,
        save_foveated_crops=args.save_foveated,
    )
    run_res = runner.run(source=source, run_id=args.run_id, out_dir=args.out)
    report = evaluate_replay(run_res, bundle)

    if args.out:
        out_path = Path(args.out)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "eval_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_path / "eval_report.md").write_text(
            format_comparison_markdown([report]), encoding="utf-8"
        )
    print(format_comparison_markdown([report]))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    source = ImageSequenceSource(args.manifest)
    bundle = load_annotation_bundle(args.annotations)
    policy_names = [p.strip() for p in args.policies.split(",") if p.strip()]
    reports = []
    for name in policy_names:
        clock = FakeClock(0)
        policy = build_trigger_policy(name)
        runner = ReplayRunner(
            policy=policy,
            clock=clock,
            seed=args.seed,
            save_foveated_crops=args.save_foveated,
        )
        policy_out = Path(args.out) / name if args.out else None
        run_res = runner.run(source=source, run_id=f"compare_{name}", out_dir=policy_out)
        reports.append(evaluate_replay(run_res, bundle))

    md = format_comparison_markdown(reports)
    if args.out:
        out_path = Path(args.out)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "comparison.md").write_text(md, encoding="utf-8")
        (out_path / "comparison.json").write_text(
            json.dumps([r.model_dump() for r in reports], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    print(md)
    return 0


def _cmd_export_packet(args: argparse.Namespace) -> int:
    packets_file = Path(args.packets)
    raw_list = json.loads(packets_file.read_text(encoding="utf-8"))
    packets = [EvidencePacket.model_validate(item) for item in raw_list]
    target = next((p for p in packets if p.packet_id == args.packet_id), None)
    if target is None:
        raise ValueError(f"Packet ID {args.packet_id!r} not found in {packets_file}")
    exported = export_evidence_packet_for_review(
        packet=target,
        source_base_dir=Path(args.source_dir),
        out_dir=Path(args.out),
    )
    print(f"Exported evidence bundle to: {exported}")
    return 0


def _cmd_import_review(args: argparse.Namespace) -> int:
    out_file = import_manual_review_to_cassette(
        export_json_path=Path(args.export_json),
        review_json_path=Path(args.review_json),
        out_cassette_path=Path(args.out),
        cassette_id=args.cassette_id,
    )
    print(f"Created sanitized cassette at: {out_file}")
    return 0


def _cmd_schemas(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    schemas = export_json_schemas()
    for name, schema in schemas.items():
        (out_dir / f"{name}.schema.json").write_text(
            json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"Exported {len(schemas)} Phase-1 JSON schemas to: {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ava", description="AVA Phase-1 headless replay & eval CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    policy_choices = [
        "fixed",
        "pixel_diff",
        "noise_tolerant",
        "adaptive_attention",
        "hybrid_attention_v1",
    ]

    p_rep = sub.add_parser("replay", help="Run a deterministic replay on a normalized manifest")
    p_rep.add_argument("--manifest", required=True)
    p_rep.add_argument("--policy", default="pixel_diff", choices=policy_choices)
    p_rep.add_argument("--provider", default="none", choices=["none", "mock", "recorded"])
    p_rep.add_argument("--cassette", default=None)
    p_rep.add_argument("--seed", type=int, default=0)
    p_rep.add_argument("--run-id", default="cli_replay")
    p_rep.add_argument("--out", default=None)
    p_rep.add_argument("--save-foveated", action="store_true", help="Export low-res global + HQ ROI crops")
    p_rep.set_defaults(func=_cmd_replay)

    p_ev = sub.add_parser("eval", help="Evaluate one policy against sparse annotations")
    p_ev.add_argument("--manifest", required=True)
    p_ev.add_argument("--annotations", required=True)
    p_ev.add_argument("--policy", default="pixel_diff", choices=policy_choices)
    p_ev.add_argument("--seed", type=int, default=0)
    p_ev.add_argument("--run-id", default="cli_eval")
    p_ev.add_argument("--out", default=None)
    p_ev.add_argument("--save-foveated", action="store_true", help="Export low-res global + HQ ROI crops")
    p_ev.set_defaults(func=_cmd_eval)

    p_cmp = sub.add_parser("compare", help="Compare multiple trigger policies on the same manifest")
    p_cmp.add_argument("--manifest", required=True)
    p_cmp.add_argument("--annotations", required=True)
    p_cmp.add_argument(
        "--policies",
        default="fixed,pixel_diff,noise_tolerant,adaptive_attention,hybrid_attention_v1",
    )
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--out", default=None)
    p_cmp.add_argument("--save-foveated", action="store_true", help="Export low-res global + HQ ROI crops")
    p_cmp.set_defaults(func=_cmd_compare)

    p_exp = sub.add_parser("export-packet", help="Export an EvidencePacket for manual subscription review")
    p_exp.add_argument("--packets", required=True)
    p_exp.add_argument("--packet-id", required=True)
    p_exp.add_argument("--source-dir", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.set_defaults(func=_cmd_export_packet)

    p_imp = sub.add_parser("import-review", help="Import manual review JSON into a sanitized cassette")
    p_imp.add_argument("--export-json", required=True)
    p_imp.add_argument("--review-json", required=True)
    p_imp.add_argument("--out", required=True)
    p_imp.add_argument("--cassette-id", default="manual_spot_check")
    p_imp.set_defaults(func=_cmd_import_review)

    p_sch = sub.add_parser("schemas", help="Export Phase-1 contract JSON Schemas")
    p_sch.add_argument("--out", required=True)
    p_sch.set_defaults(func=_cmd_schemas)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
