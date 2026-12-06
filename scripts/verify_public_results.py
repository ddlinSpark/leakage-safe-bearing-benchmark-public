"""Compare a fresh reproduction with the reference result registry."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = [
    "experiment_type",
    "method",
    "model",
    "evaluation_mode",
    "fold",
    "seed",
    "label_ratio",
    "threshold",
]
METRICS = [
    "macro_f1",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "ece",
    "nll",
    "brier",
    "raw_macro_f1",
    "raw_accuracy",
    "raw_ece",
    "raw_nll",
    "raw_brier",
    "best_val_macro_f1",
    "best_epoch",
    "epochs_ran",
    "pseudo_count",
    "pseudo_coverage",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduced", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reproduced_root = args.reproduced.resolve()
    reference_root = args.reference.resolve()
    reference_tables = sorted(reference_root.rglob("raw_runs.csv"))
    records = []
    total_rows = 0
    exact_macro_f1 = 0
    maximum_difference = 0.0
    for reference_path in reference_tables:
        relative = reference_path.relative_to(reference_root)
        reproduced_path = reproduced_root / relative
        if not reproduced_path.is_file():
            raise FileNotFoundError(reproduced_path)
        reference = pd.read_csv(reference_path)
        reproduced = pd.read_csv(reproduced_path)
        if len(reference) != len(reproduced):
            raise ValueError(
                f"Row-count mismatch for {relative}: "
                f"{len(reproduced)} != {len(reference)}"
            )
        merged = reproduced.merge(
            reference,
            on=KEYS,
            how="outer",
            suffixes=("_reproduced", "_reference"),
            indicator=True,
        )
        if not merged["_merge"].eq("both").all():
            raise ValueError(f"Evaluation key mismatch for {relative}")
        table_maximum = 0.0
        table_exact_macro = 0
        for metric in METRICS:
            reproduced_values = pd.to_numeric(
                merged[f"{metric}_reproduced"],
                errors="coerce",
            )
            reference_values = pd.to_numeric(
                merged[f"{metric}_reference"],
                errors="coerce",
            )
            difference = np.abs(
                reproduced_values.to_numpy()
                - reference_values.to_numpy()
            )
            finite = difference[np.isfinite(difference)]
            if finite.size:
                table_maximum = max(table_maximum, float(finite.max()))
        difference = np.abs(
            merged["macro_f1_reproduced"]
            - merged["macro_f1_reference"]
        )
        table_exact_macro = int(difference.eq(0).sum())
        exact_macro_f1 += table_exact_macro
        total_rows += len(reference)
        maximum_difference = max(maximum_difference, table_maximum)
        records.append(
            {
                "table": relative.as_posix(),
                "rows": len(reference),
                "exact_macro_f1": table_exact_macro,
                "maximum_metric_difference": table_maximum,
                "raw_runs_sha256": sha256(reproduced_path),
            }
        )

    payload = {
        "status": "PASS" if exact_macro_f1 == total_rows else "FAIL",
        "tables": len(records),
        "result_rows": total_rows,
        "exact_macro_f1_rows": exact_macro_f1,
        "maximum_numeric_metric_difference": maximum_difference,
        "comparisons": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
