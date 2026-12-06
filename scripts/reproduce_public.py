"""Run the complete public-bearing benchmark reproduction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_CACHE = ROOT / "data" / "public" / "paderborn" / "pu_4class_w8192.npz"
RAW_CACHE = ROOT / "data" / "public" / "paderborn" / "pu_4class_w8192_raw.npz"
VARIANT_DIR = ROOT / "data" / "public" / "paderborn" / "cwt_sensitivity"
NORMALIZATION_DIR = ROOT / "data" / "public" / "paderborn" / "normalization_b"
EXPECTED_CANONICAL_SHA256 = (
    "a898abcb63e17ee68f2014d19b4d0f675b6c4d19a9abc89376031a78c3a23df4"
)


class CommandFailed(RuntimeError):
    def __init__(self, return_code: int, command: list[str]) -> None:
        self.return_code = return_code
        self.command = command
        super().__init__(
            f"Command failed with exit code {return_code}: {' '.join(command)}"
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def run(arguments: list[str], log_handle) -> None:
    command = [sys.executable, *arguments]
    print(f"\n$ {' '.join(command)}", flush=True)
    log_handle.write(f"\n$ {' '.join(command)}\n")
    log_handle.flush()
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    completed = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert completed.stdout is not None
    for line in completed.stdout:
        print(line, end="", flush=True)
        log_handle.write(line)
        log_handle.flush()
    return_code = completed.wait()
    if return_code:
        raise CommandFailed(return_code, command)


def count_rows(results_dir: Path) -> int:
    import pandas as pd

    path = results_dir / "raw_runs.csv"
    return len(pd.read_csv(path)) if path.is_file() else 0


def run_training(
    arguments: list[str],
    *,
    result_dir: Path,
    expected_rows: int,
    log_handle,
) -> None:
    try:
        run(arguments, log_handle)
        return
    except CommandFailed as exc:
        known_shutdown_exit = exc.return_code in {1, 3221226505, -1073740791}
        if not known_shutdown_exit:
            raise
    rows_path = result_dir / "raw_runs.csv"
    if not rows_path.is_file():
        raise RuntimeError(f"Missing result table after failed process: {rows_path}")
    import pandas as pd

    rows = pd.read_csv(rows_path)
    if len(rows) != expected_rows or not rows["status"].eq("success").all():
        raise RuntimeError(
            "Training process exited abnormally before completing "
            f"{expected_rows} successful rows: {rows_path}"
        )
    message = (
        f"Accepted Windows native shutdown exit for completed table: {rows_path} "
        f"({len(rows)} successful rows)"
    )
    print(message, flush=True)
    log_handle.write(message + "\n")
    log_handle.flush()


def prepare_data(args: argparse.Namespace, log_handle) -> None:
    if args.download_data:
        run(
            [
                "scripts/prepare_data.py",
                "--workers",
                str(args.workers),
            ],
            log_handle,
        )
        run(["scripts/verify_paderborn_archives.py"], log_handle)
    if not CANONICAL_CACHE.is_file():
        raise FileNotFoundError(
            f"Canonical data is missing: {CANONICAL_CACHE}. "
            "Re-run with --download-data."
        )
    digest = sha256(CANONICAL_CACHE)
    if digest != EXPECTED_CANONICAL_SHA256:
        raise RuntimeError(
            f"Canonical cache hash mismatch: expected "
            f"{EXPECTED_CANONICAL_SHA256}, got {digest}"
        )
    print(f"Canonical cache verified: {digest}", flush=True)

    if not RAW_CACHE.is_file():
        run(
            [
                "-m",
                "spindle_cnn.public_benchmark.paderborn_raw_windows",
                "--validate",
            ],
            log_handle,
        )

    variant_paths = [
        VARIANT_DIR / f"{name}.npz"
        for name in (
            "no_max_norm",
            "log_magnitude",
            "resolution_128",
            "scales_32",
            "scales_64",
            "real_imag",
        )
    ]
    if not all(path.is_file() for path in variant_paths):
        run(
            [
                "-m",
                "spindle_cnn.public_benchmark.cwt_sensitivity",
                "--workers",
                str(args.workers),
            ],
            log_handle,
        )

    normalization_paths = [
        NORMALIZATION_DIR / f"fold{fold}.npz" for fold in range(4)
    ]
    if not all(path.is_file() for path in normalization_paths):
        run(
            [
                "scripts/run_preprocessing_sensitivity.py",
                "--kind",
                "normalization",
                "--prepare-only",
                "--workers",
                str(args.workers),
            ],
            log_handle,
        )

    verify_cache_manifest(
        ROOT / "configs" / "data_manifests" / "cwt_sensitivity_caches.csv",
        VARIANT_DIR,
        key_column="variant",
    )
    verify_cache_manifest(
        ROOT / "configs" / "data_manifests" / "normalization_b_caches.csv",
        NORMALIZATION_DIR,
        key_column="fold",
    )


def verify_cache_manifest(
    manifest_path: Path,
    cache_dir: Path,
    *,
    key_column: str,
) -> None:
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        path = cache_dir / f"{row[key_column]}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        observed_size = path.stat().st_size
        expected_size = int(row["bytes"])
        if observed_size != expected_size:
            raise RuntimeError(
                f"Cache size mismatch for {path}: "
                f"{observed_size} != {expected_size}"
            )
        observed_hash = sha256(path)
        if observed_hash != row["sha256"]:
            raise RuntimeError(
                f"Cache hash mismatch for {path}: "
                f"{observed_hash} != {row['sha256']}"
            )
    print(
        f"Verified {len(rows)} cache files from {manifest_path.name}",
        flush=True,
    )


def run_experiments(
    results_dir: Path,
    *,
    canonical_only: bool,
    resume: bool,
    workers: int,
    allow_dirty: bool,
    log_handle,
) -> None:
    common = [] if resume else ["--no-resume"]
    if allow_dirty:
        common.append("--allow-dirty")

    run_training(
        [
            "scripts/run_main_benchmark.py",
            "--experiment",
            "all",
            "--output-dir",
            str(results_dir),
            *common,
        ],
        result_dir=results_dir,
        expected_rows=320,
        log_handle=log_handle,
    )
    run_training(
        [
            "scripts/run_external_baselines.py",
            "--output-dir",
            str(results_dir / "sota"),
            *common,
        ],
        result_dir=results_dir / "sota",
        expected_rows=40,
        log_handle=log_handle,
    )
    if canonical_only:
        return

    run_training(
        [
            "-m",
            "spindle_cnn.experiments.run_cwt_sensitivity",
            "--output-dir",
            str(results_dir / "cwt_sensitivity"),
            *common,
        ],
        result_dir=results_dir / "cwt_sensitivity",
        expected_rows=120,
        log_handle=log_handle,
    )
    run_training(
        [
            "-m",
            "spindle_cnn.experiments.run_normalization_sensitivity",
            "--output-dir",
            str(results_dir / "normalization_sensitivity"),
            "--workers",
            str(workers),
            *common,
        ],
        result_dir=results_dir / "normalization_sensitivity",
        expected_rows=60,
        log_handle=log_handle,
    )
    run_training(
        [
            "-m",
            "spindle_cnn.experiments.run_benchmark",
            "--config",
            "configs/paderborn_self_training_sensitivity.json",
            "--experiment",
            "all",
            "--output-dir",
            str(results_dir / "self_training_sensitivity"),
            *common,
        ],
        result_dir=results_dir / "self_training_sensitivity",
        expected_rows=40,
        log_handle=log_handle,
    )
    run_training(
        [
            "-m",
            "spindle_cnn.experiments.run_benchmark",
            "--config",
            "configs/paderborn_training_budget_30.json",
            "--experiment",
            "main",
            "--output-dir",
            str(results_dir / "training_budget_30"),
            *common,
        ],
        result_dir=results_dir / "training_budget_30",
        expected_rows=80,
        log_handle=log_handle,
    )
    run_training(
        [
            "-m",
            "spindle_cnn.experiments.run_benchmark",
            "--config",
            "configs/paderborn_baseline_tuning_lr001.json",
            "--experiment",
            "main",
            "--output-dir",
            str(results_dir / "baseline_tuning"),
            *common,
        ],
        result_dir=results_dir / "baseline_tuning",
        expected_rows=80,
        log_handle=log_handle,
    )
    run_training(
        [
            "-m",
            "spindle_cnn.experiments.run_benchmark",
            "--config",
            "configs/paderborn_main.json",
            "--experiment",
            "main",
            "--methods",
            "raw_cnn,cwt_cnn,cwt_gru,cwt_gru_selftrain",
            "--output-dir",
            str(results_dir / "calibration_recheck"),
            *common,
        ],
        result_dir=results_dir / "calibration_recheck",
        expected_rows=80,
        log_handle=log_handle,
    )


def count_all_rows(results_dir: Path) -> int:
    import pandas as pd

    return sum(
        len(pd.read_csv(path))
        for path in sorted(results_dir.rglob("raw_runs.csv"))
    )


def verify_results(
    results_dir: Path,
    *,
    canonical_only: bool,
    log_handle,
) -> None:
    run(
        [
            "scripts/generate_statistics.py",
            "--results-dir",
            str(results_dir),
        ],
        log_handle,
    )
    run(
        [
            "scripts/build_experiment_registry.py",
            "--results-dir",
            str(results_dir),
        ],
        log_handle,
    )
    if results_dir.resolve() == (ROOT / "results").resolve():
        run(["scripts/build_results_catalog.py"], log_handle)

    expected = 360 if canonical_only else 820
    observed = count_all_rows(results_dir)
    if observed != expected:
        raise RuntimeError(f"Expected {expected} result rows, found {observed}")

    directories = sorted(
        {path.parent for path in results_dir.rglob("raw_runs.csv")},
        key=lambda path: len(path.parts),
    )
    for directory in directories:
        run(
            [
                "scripts/recheck_run.py",
                "--results-dir",
                str(directory),
                "--all",
            ],
            log_handle,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results_public_reproduction",
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Download and extract the Paderborn archives before running.",
    )
    parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="Run only the 320 canonical and 40 external evaluations.",
    )
    parser.add_argument(
        "--reuse-results",
        action="store_true",
        help="Skip training and verify an already completed result directory.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume exact run_id/config_hash matches after an interruption.",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    results_dir = args.results_dir.resolve()
    if (
        (results_dir / "raw_runs.csv").exists()
        and not args.reuse_results
        and not args.resume
    ):
        raise RuntimeError(
            f"{results_dir} already contains canonical results. "
            "Choose a new directory or pass --reuse-results."
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "reproduction.log"
    with log_path.open("a", encoding="utf-8") as log_handle:
        log_handle.write(f"\n=== reproduction started {time.ctime()} ===\n")
        prepare_data(args, log_handle)
        if args.reuse_results:
            pass
        else:
            run_experiments(
                results_dir,
                canonical_only=args.canonical_only,
                resume=args.resume,
                workers=args.workers,
                allow_dirty=args.allow_dirty,
                log_handle=log_handle,
            )
        verify_results(
            results_dir,
            canonical_only=args.canonical_only,
            log_handle=log_handle,
        )
        elapsed = time.time() - started
        summary = {
            "status": "success",
            "elapsed_seconds": elapsed,
            "elapsed_hours": elapsed / 3600,
            "canonical_only": args.canonical_only,
            "result_rows": count_all_rows(results_dir),
            "canonical_cache_sha256": sha256(CANONICAL_CACHE),
            "python": sys.version,
        }
        summary_path = results_dir / "reproduction_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        log_handle.write(json.dumps(summary, indent=2) + "\n")
        print(f"\nReproduction complete in {elapsed / 3600:.2f} hours.")
        print(f"Results: {results_dir}")


if __name__ == "__main__":
    main()
