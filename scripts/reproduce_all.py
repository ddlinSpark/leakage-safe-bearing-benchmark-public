"""Verify retained results or rerun the complete benchmark workflow."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(arguments: list[str]) -> None:
    completed = subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-benchmark",
        action="store_true",
        help="Train the canonical, label, threshold, and external matrices first.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip pytest and the lightweight smoke test.",
    )
    args = parser.parse_args()

    if args.run_benchmark:
        run(
            [
                "scripts/run_main_benchmark.py",
                "--experiment",
                "all",
                "--no-resume",
            ]
        )
        run(["scripts/run_external_baselines.py", "--no-resume"])

    if not args.skip_tests:
        run(["-m", "pytest", "-q"])
        run(["scripts/smoke_test.py"])

    run(["scripts/generate_statistics.py"])
    run(["scripts/build_experiment_registry.py"])
    run(["scripts/build_results_catalog.py"])
    print("Reproduction workflow complete.")


if __name__ == "__main__":
    main()
