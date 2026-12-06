"""Build a self-contained public experiment release directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRECTORIES = {
    ".git",
    ".idea",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "artifacts",
    "docs",
    "figures",
    "results",
    "results_public_reproduction",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def ignore_directories(directory: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name in EXCLUDED_DIRECTORIES
        or name.endswith(".egg-info")
    }


def file_statistics(root: Path) -> tuple[int, int]:
    files = [path for path in root.rglob("*") if path.is_file()]
    return len(files), sum(path.stat().st_size for path in files)


def count_result_rows(results_dir: Path) -> int:
    return sum(
        len(pd.read_csv(path))
        for path in sorted(results_dir.rglob("raw_runs.csv"))
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-commit", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    output = args.output.resolve()
    if not (results_dir / "reproduction_summary.json").is_file():
        raise FileNotFoundError(results_dir / "reproduction_summary.json")
    summary = json.loads(
        (results_dir / "reproduction_summary.json").read_text(encoding="utf-8")
    )
    if summary.get("status") != "success":
        raise ValueError("Results are not marked as a successful reproduction")
    if count_result_rows(results_dir) != 820:
        raise ValueError("Expected 820 result rows")
    if output.exists():
        raise FileExistsError(output)
    if ROOT == output or ROOT in output.parents:
        raise ValueError("The public release must be outside the source tree")

    shutil.copytree(ROOT, output, ignore=ignore_directories)
    shutil.copytree(results_dir, output / "results")

    markdown = [path for path in output.rglob("*.md") if path.is_file()]
    docx = [path for path in output.rglob("*.docx") if path.is_file()]
    if [path.name for path in markdown] != ["README.md"]:
        raise RuntimeError(f"Unexpected Markdown files: {markdown}")
    if docx:
        raise RuntimeError(f"Unexpected DOCX files: {docx}")

    file_count, byte_count = file_statistics(output)
    manifest = {
        "status": "public-release",
        "experiment_commit": args.experiment_commit,
        "environment": {
            "python": "3.13",
            "torch": "2.11.0+cu130",
            "cuda": "13.0",
            "numpy": "2.1.3",
            "pandas": "2.2.3",
            "scipy": "1.15.3",
            "scikit-learn": "1.6.1",
            "pywavelets": "1.8.0",
        },
        "result_rows": count_result_rows(output / "results"),
        "file_count": file_count,
        "size_bytes": byte_count,
        "canonical_cache_sha256": sha256(
            output / "data" / "public" / "paderborn" / "pu_4class_w8192.npz"
        ),
        "raw_runs_sha256": sha256(output / "results" / "raw_runs.csv"),
        "reproduction_summary": summary,
    }
    (output / "PUBLIC_RELEASE.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
