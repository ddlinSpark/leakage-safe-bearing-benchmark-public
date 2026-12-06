"""Independent split and canonical-result audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from .constants import MODEL_LABELS, PROTOCOL_RESULT_COLUMNS, SPLIT_AUDIT_COLUMNS
from .metadata import LadderContext
from .plans import SplitPlan


def _partition_frames(
    samples: pd.DataFrame,
    plan: SplitPlan,
) -> dict[str, pd.DataFrame]:
    return {
        "train": samples.iloc[plan.train].copy(),
        "validation": samples.iloc[plan.validation].copy(),
        "test": samples.iloc[plan.test].copy(),
    }


def _set_string(values: set[Any]) -> str:
    return ";".join(str(value) for value in sorted(values))


def _pairwise_overlap(first: set[Any], second: set[Any]) -> set[Any]:
    return set(first) & set(second)


def audit_plan(context: LadderContext, plan: SplitPlan) -> dict[str, Any]:
    frames = _partition_frames(context.samples, plan)
    failures: list[str] = []
    for name in ("train", "validation", "test"):
        if frames[name].empty:
            failures.append(f"{name} is empty")

    index_sets = {
        name: set(frame["window_id"].astype(int).tolist())
        for name, frame in frames.items()
    }
    recording_sets = {
        name: set(frame["recording_id"].astype(str).tolist())
        for name, frame in frames.items()
    }
    bearing_sets = {
        name: set(frame["bearing_id"].astype(str).tolist())
        for name, frame in frames.items()
    }
    condition_id_sets = {
        name: set(frame["operating_condition_id"].astype(int).tolist())
        for name, frame in frames.items()
    }
    condition_name_sets = {
        name: set(frame["operating_condition"].astype(str).tolist())
        for name, frame in frames.items()
    }
    source_window_sets = {
        name: set(
            zip(
                frame["source_file"],
                frame["window_start"].astype(int),
                frame["window_end_exclusive"].astype(int),
                strict=True,
            )
        )
        for name, frame in frames.items()
    }

    recording_overlap = sum(
        len(_pairwise_overlap(recording_sets[left], recording_sets[right]))
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    )
    source_window_overlap = sum(
        len(_pairwise_overlap(source_window_sets[left], source_window_sets[right]))
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    )
    window_overlap = sum(
        len(_pairwise_overlap(index_sets[left], index_sets[right]))
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    )
    all_indices = np.concatenate([plan.train, plan.validation, plan.test])
    all_indices_unique = len(np.unique(all_indices)) == len(all_indices)
    full_coverage = (
        len(all_indices) == len(context.samples)
        and np.array_equal(np.sort(all_indices), np.arange(len(context.samples)))
    )
    if plan.protocol == "P4":
        coverage_status = (
            "PASS (canonical eligible subset)"
            if all_indices_unique
            else "FAIL"
        )
    else:
        coverage_status = "PASS" if full_coverage else "FAIL"
        if not full_coverage:
            failures.append("partitions do not cover every canonical window exactly once")
    if not all_indices_unique:
        failures.append("window occurs in more than one partition")
    if recording_overlap:
        failures.append(f"recording overlap={recording_overlap}")
    if source_window_overlap:
        failures.append(f"source-window overlap={source_window_overlap}")
    if window_overlap:
        failures.append(f"window overlap={window_overlap}")

    all_classes = set(range(len(context.class_names)))
    class_sets = {
        name: set(frame["fault_class_id"].astype(int).tolist())
        for name, frame in frames.items()
    }
    for name, observed in class_sets.items():
        if observed != all_classes:
            failures.append(f"{name} class coverage={sorted(observed)}")

    bearing_train_validation = _pairwise_overlap(
        bearing_sets["train"],
        bearing_sets["validation"],
    )
    bearing_train_test = _pairwise_overlap(bearing_sets["train"], bearing_sets["test"])
    bearing_validation_test = _pairwise_overlap(
        bearing_sets["validation"],
        bearing_sets["test"],
    )
    condition_train_validation = _pairwise_overlap(
        condition_id_sets["train"],
        condition_id_sets["validation"],
    )
    condition_train_test = _pairwise_overlap(
        condition_id_sets["train"],
        condition_id_sets["test"],
    )
    condition_validation_test = _pairwise_overlap(
        condition_id_sets["validation"],
        condition_id_sets["test"],
    )

    if plan.protocol in {"P2", "P4"} and (bearing_train_test or bearing_validation_test):
        failures.append("test bearing identities overlap fitting partitions")
    if plan.protocol == "P2" and bearing_train_validation:
        failures.append("train and validation bearing identities overlap")
    if plan.protocol in {"P3", "P4"} and (
        condition_train_test or condition_validation_test
    ):
        failures.append("held-out condition occurs in train or validation")

    class_distribution_status = (
        "PASS" if all(observed == all_classes for observed in class_sets.values()) else "FAIL"
    )
    return {
        "protocol": plan.protocol,
        "split_id": plan.split_id,
        "train_windows": len(plan.train),
        "val_windows": len(plan.validation),
        "test_windows": len(plan.test),
        "train_recordings": len(recording_sets["train"]),
        "val_recordings": len(recording_sets["validation"]),
        "test_recordings": len(recording_sets["test"]),
        "train_bearings": _set_string(bearing_sets["train"]),
        "val_bearings": _set_string(bearing_sets["validation"]),
        "test_bearings": _set_string(bearing_sets["test"]),
        "train_conditions": _set_string(condition_name_sets["train"]),
        "val_conditions": _set_string(condition_name_sets["validation"]),
        "test_conditions": _set_string(condition_name_sets["test"]),
        "bearing_overlap": (
            "allowed"
            if plan.protocol in {"P1", "P3"}
            else str(len(bearing_train_test) + len(bearing_validation_test))
        ),
        "condition_overlap": (
            "allowed"
            if plan.protocol in {"P1", "P2"}
            else str(len(condition_train_test) + len(condition_validation_test))
        ),
        "recording_overlap": recording_overlap,
        "source_window_overlap": source_window_overlap,
        "status": "PASS" if not failures else "FAIL",
        "condition_fold": (
            "NA" if plan.condition_fold is None else int(plan.condition_fold)
        ),
        "held_out_condition": plan.held_out_condition or "NA",
        "held_out_bearings": ";".join(plan.held_out_bearings) or "NA",
        "split_seed": "NA" if plan.split_seed is None else int(plan.split_seed),
        "window_overlap": window_overlap,
        "bearing_train_validation_overlap": _set_string(
            bearing_train_validation
        )
        or "0",
        "bearing_train_test_overlap": _set_string(bearing_train_test) or "0",
        "bearing_validation_test_overlap": _set_string(
            bearing_validation_test
        )
        or "0",
        "condition_train_validation_overlap": _set_string(
            condition_train_validation
        )
        or "0",
        "condition_train_test_overlap": _set_string(condition_train_test) or "0",
        "condition_validation_test_overlap": _set_string(
            condition_validation_test
        )
        or "0",
        "train_class_counts": _class_counts(frames["train"], context.class_names),
        "val_class_counts": _class_counts(frames["validation"], context.class_names),
        "test_class_counts": _class_counts(frames["test"], context.class_names),
        "class_distribution_status": class_distribution_status,
        "coverage_status": coverage_status,
        "failure_reasons": "; ".join(failures),
    }


def _class_counts(frame: pd.DataFrame, class_names: list[str]) -> str:
    counts = frame["fault_class_id"].value_counts().to_dict()
    return ";".join(
        f"{class_names[class_id]}={int(counts.get(class_id, 0))}"
        for class_id in range(len(class_names))
    )


def split_audit_frame(
    context: LadderContext,
    plans: list[SplitPlan],
) -> pd.DataFrame:
    rows = [audit_plan(context, plan) for plan in plans]
    frame = pd.DataFrame(rows)
    leading = [column for column in SPLIT_AUDIT_COLUMNS if column in frame]
    return frame[leading + [column for column in frame if column not in leading]]


def canonical_p4_reuse(
    context: LadderContext,
    plans: list[SplitPlan],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(context.canonical_results_path)
    required_columns = {
        "run_id",
        "experiment_type",
        "protocol",
        "split_version",
        "method",
        "fold",
        "seed",
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "train_windows",
        "validation_windows",
        "test_windows",
        "best_epoch",
        "train_time_s",
        "git_commit",
        "status",
    }
    # balanced_accuracy is derived from saved test predictions when absent.
    missing = sorted((required_columns - {"balanced_accuracy"}) - set(raw.columns))
    if missing:
        raise ValueError(f"Canonical result registry is missing columns: {missing}")
    selected = raw.loc[
        raw["experiment_type"].astype(str).eq("main")
        & raw["method"].astype(str).isin(context.models)
    ].copy()
    expected_protocol = str(context.canonical_config["dataset"]["protocol"])
    expected_split_version = str(
        context.canonical_config["dataset"]["split_version"]
    )
    expected_keys = {
        (method, fold, seed)
        for method in context.models
        for fold in context.folds
        for seed in context.model_seeds
    }
    observed_keys = {
        (str(row.method), int(row.fold), int(row.seed))
        for row in selected.itertuples(index=False)
    }
    problems: list[str] = []
    if observed_keys != expected_keys:
        problems.append(
            f"canonical method/fold/seed keys differ: missing="
            f"{sorted(expected_keys - observed_keys)}, extra="
            f"{sorted(observed_keys - expected_keys)}"
        )
    if not selected["status"].astype(str).eq("success").all():
        problems.append("canonical P4 registry contains non-success rows")
    if not selected["protocol"].astype(str).eq(expected_protocol).all():
        problems.append("canonical P4 result protocol does not match the config")
    if not selected["split_version"].astype(str).eq(expected_split_version).all():
        problems.append("canonical P4 split version does not match the config")
    if not selected["run_id"].astype(str).is_unique:
        problems.append("canonical P4 result run IDs are not unique")

    plan_by_fold = {
        int(plan.condition_fold): plan
        for plan in plans
        if plan.protocol == "P4"
    }
    rows: list[dict[str, Any]] = []
    run_index_rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        fold = int(row.fold)
        plan = plan_by_fold[fold]
        predictions_path = (
            context.canonical_results_path.parent / "runs" / str(row.run_id) / "predictions.npz"
        )
        balanced_accuracy = float(row.macro_recall) if hasattr(row, "macro_recall") else np.nan
        prediction_status = "UNVERIFIED"
        if predictions_path.is_file():
            with np.load(predictions_path, allow_pickle=False) as predictions:
                labels = predictions["labels"]
                predicted = predictions["predictions"]
            observed_accuracy = float(accuracy_score(labels, predicted))
            observed_macro_f1 = float(
                f1_score(labels, predicted, average="macro", zero_division=0)
            )
            observed_balanced = float(balanced_accuracy_score(labels, predicted))
            if not np.isclose(observed_accuracy, float(row.accuracy), atol=1e-8):
                problems.append(f"{row.run_id}: saved accuracy does not reproduce")
            if not np.isclose(observed_macro_f1, float(row.macro_f1), atol=1e-8):
                problems.append(f"{row.run_id}: saved Macro-F1 does not reproduce")
            balanced_accuracy = observed_balanced
            prediction_status = "VERIFIED"
        elif not np.isfinite(balanced_accuracy):
            problems.append(f"{row.run_id}: no saved predictions or macro recall")

        result = {
            "protocol": "P4",
            "protocol_label": plan.label,
            "split_id": plan.split_id,
            "condition_fold": fold,
            "held_out_condition": context.load_to_condition[fold],
            "held_out_bearings": ";".join(plan.held_out_bearings),
            "split_seed": "NA",
            "model_seed": int(row.seed),
            "model": str(row.method),
            "model_label": MODEL_LABELS[str(row.method)],
            "config_path": str(row.config_path),
            "checkpoint_path": "NA",
            "macro_f1": float(row.macro_f1),
            "accuracy": float(row.accuracy),
            "balanced_accuracy": balanced_accuracy,
            "train_samples": int(row.train_windows),
            "val_samples": int(row.validation_windows),
            "test_samples": int(row.test_windows),
            "selected_epoch": int(row.best_epoch),
            "runtime_seconds": float(row.train_time_s),
            "git_commit": str(row.git_commit),
            "status": "success",
            "run_id": str(row.run_id),
            "failure_reason": "",
            "split_hash": plan.split_hash,
            "dataset_hash": str(getattr(row, "dataset_hash", "NA")),
            "source": "canonical_reuse",
            "train_loss": float(getattr(row, "train_loss", np.nan)),
            "val_best_macro_f1": float(
                getattr(row, "best_val_macro_f1", np.nan)
            ),
        }
        rows.append(result)
        run_index_rows.append(
            {
                "run_id": str(row.run_id),
                "method": str(row.method),
                "fold": fold,
                "model_seed": int(row.seed),
                "predictions_path": predictions_path.relative_to(
                    context.root
                ).as_posix(),
                "prediction_audit": prediction_status,
                "macro_f1": float(row.macro_f1),
                "accuracy": float(row.accuracy),
                "balanced_accuracy": balanced_accuracy,
            }
        )

    if problems:
        raise ValueError("Canonical P4 reuse audit failed: " + " | ".join(problems))
    frame = pd.DataFrame(rows)
    frame = frame.loc[:, PROTOCOL_RESULT_COLUMNS]
    frame = frame.sort_values(
        ["condition_fold", "model_seed", "model"],
        kind="stable",
    ).reset_index(drop=True)
    with pd.option_context("future.no_silent_downcasting", True):
        run_index = pd.DataFrame(run_index_rows).sort_values(
            ["fold", "model_seed", "method"],
            kind="stable",
        )
    return frame, run_index.reset_index(drop=True)
