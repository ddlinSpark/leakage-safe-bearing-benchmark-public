"""Command-line interface for preparation and staged execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import analyze_protocol_ladder
from .execution import execute_protocol_ladder
from .matched_design import generate_matched_test
from .matched_analysis import analyze_matched_pilot
from .matched_execution import execute_matched_pilot
from .metadata import load_ladder_context
from .prepare import prepare_protocol_ladder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional ladder config path.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare",
        help="Generate metadata audit, manifests, leakage audit, and P4 reuse index.",
    )
    prepare.add_argument("--config", type=Path, default=argparse.SUPPRESS)

    execute = subparsers.add_parser(
        "execute",
        help="Run the smoke, pilot, or full training stage.",
    )
    execute.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    execute.add_argument("--stage", choices=("smoke", "pilot", "full"), required=True)
    execute.add_argument("--dry-run", action="store_true")
    execute.add_argument("--allow-dirty", action="store_true")

    analyze = subparsers.add_parser(
        "analyze",
        help="Regenerate summaries, figures, and the protocol report.",
    )
    analyze.add_argument("--config", type=Path, default=argparse.SUPPRESS)

    status = subparsers.add_parser(
        "status",
        help="Print the preparation and registry status without running models.",
    )
    status.add_argument("--config", type=Path, default=argparse.SUPPRESS)

    matched_generate = subparsers.add_parser(
        "matched-generate",
        help="Generate matched-test manifests and the exact-equality audit.",
    )
    matched_generate.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
    )

    matched_pilot = subparsers.add_parser(
        "matched-pilot",
        help="Run only the Raw 1D-CNN seed-42 matched-test pilot.",
    )
    matched_pilot.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
    )
    matched_pilot.add_argument("--allow-dirty", action="store_true")

    matched_analysis = subparsers.add_parser(
        "matched-analyze",
        help="Regenerate only the Raw CNN matched-test pilot analysis.",
    )
    matched_analysis.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    if args.command == "prepare":
        payload = prepare_protocol_ladder(root=root, config_path=args.config)
    elif args.command == "execute":
        payload = execute_protocol_ladder(
            stage=args.stage,
            dry_run=args.dry_run,
            allow_dirty=args.allow_dirty,
            root=root,
            config_path=args.config,
        )
    elif args.command == "analyze":
        context = load_ladder_context(root=root, config_path=args.config)
        payload = analyze_protocol_ladder(context)
    elif args.command == "status":
        context = load_ladder_context(root=root, config_path=args.config)
        results_path = context.output_dir / "protocol_ladder_results.csv"
        payload = {
            "prepared": (context.output_dir / "split_audit.csv").is_file(),
            "results_registry": results_path.is_file(),
            "result_rows": (
                sum(1 for _ in results_path.open(encoding="utf-8")) - 1
                if results_path.is_file()
                else 0
            ),
            "pilot_report": (
                context.output_dir / "PROTOCOL_LADDER_PILOT_REPORT.md"
            ).is_file(),
            "full_report": (
                context.output_dir / "PROTOCOL_LADDER_REPORT.md"
            ).is_file(),
        }
    elif args.command == "matched-generate":
        context = load_ladder_context(root=root, config_path=args.config)
        generated = generate_matched_test(context)
        payload = {
            "status": generated["status"],
            "manifest_count": generated["manifest_count"],
            "audit_path": generated["audit_path"],
        }
    elif args.command == "matched-pilot":
        payload = execute_matched_pilot(
            allow_dirty=args.allow_dirty,
            root=root,
            config_path=args.config,
        )
    elif args.command == "matched-analyze":
        context = load_ladder_context(root=root, config_path=args.config)
        payload = analyze_matched_pilot(context)
    else:
        raise AssertionError(args.command)
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
