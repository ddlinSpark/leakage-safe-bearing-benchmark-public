"""Matched-test 2x2 protocol design and exact-equality audit."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import PROTOCOL_BY_ID
from .io import write_csv, write_json
from .metadata import LadderContext
from .plans import SplitPlan, build_protocol_plans


MATCHED_MANIFEST_ROOT = Path("splits") / "protocol_ladder" / "matched_test"
MATCHED_RESULT_ROOT = Path("results") / "protocol_ladder" / "matched_test"

MATCHED_MANIFEST_COLUMNS = [
    "sample_id",
    "window_id",
    "recording_id",
    "source_file",
    "measurement",
    "window_start",
    "window_end_exclusive",
    "bearing_id",
    "operating_condition",
    "operating_condition_id",
    "fault_class",
    "fault_class_id",
    "damage_origin",
    "damage_location",
    "damage_type",
    "damage_severity",
    "split",
]

MATCHED_AUDIT_COLUMNS = [
    "protocol",
    "fold",
    "test_condition",
    "train_windows",
    "val_windows",
    "test_windows",
    "train_recordings",
    "val_recordings",
    "test_recordings",
    "test_id_hash",
    "p4_test_id_hash",
    "exact_test_match",
    "bearing_overlap_train_test",
    "bearing_overlap_val_test",
    "condition_overlap_train_test",
    "condition_overlap_val_test",
    "recording_overlap_train_test",
    "recording_overlap_val_test",
    "source_window_overlap",
    "status",
]

MATCHED_RESULT_COLUMNS = [
    "protocol",
    "fold",
    "model",
    "model_seed",
    "test_condition",
    "bearing_seen_in_development",
    "condition_seen_in_development",
    "exact_recordings_seen_in_development",
    "test_windows",
    "test_id_hash",
    "macro_f1",
    "accuracy",
    "balanced_accuracy",
    "best_val_macro_f1",
    "selected_epoch",
    "runtime_seconds",
    "checkpoint_path",
    "git_commit",
    "status",
    "config_path",
    "train_windows",
    "val_windows",
    "train_loss",
    "warnings",
]

EXPOSURE_BY_PROTOCOL = {
    "P1": (True, True),
    "P2": (False, True),
    "P3": (True, False),
    "P4": (False, False),
}


@dataclass(frozen=True)
class MatchedPlan:
    protocol: str
    split_id: str
    fold: int
    test_condition: int
    validation_condition: int
    train_conditions: tuple[int, ...]
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    bearing_seen_in_development: bool
    condition_seen_in_development: bool
    construction: str
    full_test: np.ndarray | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def split_hash(self) -> str:
        digest = hashlib.sha256()
        for values in (self.train, self.validation, self.test):
            digest.update(np.asarray(values, dtype="<i8").tobytes())
        return digest.hexdigest()

    @property
    def label(self) -> str:
        return PROTOCOL_BY_ID[self.protocol].label

    @property
    def condition_fold(self) -> int:
        return self.fold

    @property
    def split_seed(self) -> None:
        return None

    @property
    def held_out_bearings(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                str(value)
                for value in self.provenance.get("test_bearings", [])
            )
        )

    @property
    def held_out_condition(self) -> str:
        return str(self.test_condition)


def id_hash(values: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(sorted(int(value) for value in values), dtype="<i8").tobytes()
    ).hexdigest()


def _indices(samples: pd.DataFrame, mask: np.ndarray | pd.Series) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask, dtype=bool)).astype(np.int64)


def _seen_in(context: LadderContext, indices: np.ndarray, column: str) -> bool:
    values = set(context.samples.iloc[indices][column].tolist())
    return bool(values)


def build_matched_plans(
    context: LadderContext,
    natural_plans: list[SplitPlan] | None = None,
) -> list[MatchedPlan]:
    natural_plans = (
        build_protocol_plans(context) if natural_plans is None else natural_plans
    )
    p3_by_fold = {
        int(plan.condition_fold): plan
        for plan in natural_plans
        if plan.protocol == "P3"
    }
    p4_by_fold = {
        int(plan.condition_fold): plan
        for plan in natural_plans
        if plan.protocol == "P4"
    }
    samples = context.samples
    plans: list[MatchedPlan] = []
    for fold in context.folds:
        p4 = p4_by_fold[fold]
        p3 = p3_by_fold[fold]
        test_indices = p4.test.copy()
        test_condition = int(p4.test_conditions[0])
        validation_condition = int(p4.validation_conditions[0])
        train_conditions = tuple(int(value) for value in p4.train_conditions)
        test_bearings = set(samples.iloc[test_indices]["bearing_id"].astype(str))
        test_recordings = set(
            samples.iloc[test_indices]["recording_id"].astype(str)
        )
        all_bearings = set(samples["bearing_id"].astype(str))
        development_bearings = all_bearings - test_bearings

        p1_validation = _indices(
            samples,
            samples["operating_condition_id"].eq(validation_condition)
            & ~samples["recording_id"].isin(test_recordings),
        )
        p1_non_test = _indices(
            samples,
            ~samples["recording_id"].isin(test_recordings),
        )
        p1_validation_set = set(p1_validation.tolist())
        p1_train = np.asarray(
            [index for index in p1_non_test.tolist() if index not in p1_validation_set],
            dtype=np.int64,
        )

        p2_train = _indices(
            samples,
            samples["bearing_id"].isin(development_bearings)
            & samples["operating_condition_id"].isin(
                set(train_conditions) | {test_condition}
            ),
        )
        p2_validation = _indices(
            samples,
            samples["bearing_id"].isin(development_bearings)
            & samples["operating_condition_id"].eq(validation_condition),
        )

        protocol_indices = {
            "P1": (p1_train, p1_validation, test_indices),
            "P2": (p2_train, p2_validation, test_indices),
            "P3": (p3.train.copy(), p3.validation.copy(), test_indices),
            "P4": (p4.train.copy(), p4.validation.copy(), test_indices),
        }
        for protocol, (train, validation, test) in protocol_indices.items():
            split_id = f"{protocol.lower()}_matched_fold_{fold}"
            train_conditions_observed = tuple(
                sorted(
                    int(value)
                    for value in samples.iloc[train]["operating_condition_id"].unique()
                )
            )
            validation_conditions_observed = tuple(
                sorted(
                    int(value)
                    for value in samples.iloc[validation][
                        "operating_condition_id"
                    ].unique()
                )
            )
            plans.append(
                MatchedPlan(
                    protocol=protocol,
                    split_id=split_id,
                    fold=fold,
                    test_condition=test_condition,
                    validation_condition=validation_condition,
                    train_conditions=train_conditions_observed,
                    train=train,
                    validation=validation,
                    test=test,
                    bearing_seen_in_development=bool(
                        test_bearings
                        & set(samples.iloc[train]["bearing_id"].astype(str))
                        or test_bearings
                        & set(samples.iloc[validation]["bearing_id"].astype(str))
                    ),
                    condition_seen_in_development=bool(
                        test_condition in train_conditions_observed
                        or test_condition in validation_conditions_observed
                    ),
                    construction={
                        "P1": (
                            "P4 exact test recordings are excluded. Validation uses "
                            "the P4 validation condition across all bearings; all "
                            "remaining recordings form train."
                        ),
                        "P2": (
                            "Canonical test bearings are excluded from development. "
                            "Train uses P4 train conditions plus the test condition; "
                            "validation uses the P4 validation condition."
                        ),
                        "P3": (
                            "Natural P3 train/validation are retained; test is replaced "
                            "by the exact P4 test subset."
                        ),
                        "P4": "Canonical P4 development and exact P4 test are retained.",
                    }[protocol],
                    full_test=p3.test.copy() if protocol == "P3" else None,
                    provenance={
                        "p4_reference_split": p4.split_id,
                        "p4_test_id_hash": id_hash(test_indices),
                        "p4_validation_condition": validation_condition,
                        "p4_train_conditions": list(train_conditions),
                        "development_bearings": sorted(development_bearings),
                        "test_bearings": sorted(test_bearings),
                        "test_recordings": sorted(test_recordings),
                        "full_test_id_hash": (
                            id_hash(p3.test) if protocol == "P3" else "NA"
                        ),
                    },
                )
            )
    return sorted(plans, key=lambda plan: (plan.protocol, plan.fold))


def _split_frame(
    context: LadderContext,
    plan: MatchedPlan,
) -> tuple[pd.DataFrame, int]:
    assignment = pd.Series("unassigned", index=context.samples.index, dtype=object)
    assignment.iloc[plan.train] = "train"
    assignment.iloc[plan.validation] = "validation"
    assignment.iloc[plan.test] = "test"
    excluded_windows = int(assignment.eq("unassigned").sum())
    if excluded_windows and plan.protocol == "P1":
        raise ValueError(f"{plan.split_id} leaves windows unassigned")
    frame = context.samples.copy()
    frame["split"] = assignment.to_numpy()
    frame = frame.loc[frame["split"].ne("unassigned")]
    return (
        frame.loc[:, MATCHED_MANIFEST_COLUMNS].sort_values(
            [
                "split",
                "bearing_id",
                "operating_condition_id",
                "measurement",
                "window_start",
            ],
            kind="stable",
        ),
        excluded_windows,
    )


def matched_audit(
    context: LadderContext,
    plans: list[MatchedPlan],
) -> pd.DataFrame:
    samples = context.samples
    p4_test_by_fold = {
        plan.fold: set(plan.test.tolist()) for plan in plans if plan.protocol == "P4"
    }
    rows: list[dict[str, Any]] = []
    for plan in plans:
        train = samples.iloc[plan.train]
        validation = samples.iloc[plan.validation]
        test = samples.iloc[plan.test]
        p4_test = p4_test_by_fold[plan.fold]
        test_ids = set(plan.test.tolist())
        exact_match = test_ids == p4_test
        train_bearings = set(train["bearing_id"].astype(str))
        val_bearings = set(validation["bearing_id"].astype(str))
        test_bearings = set(test["bearing_id"].astype(str))
        train_conditions = set(train["operating_condition_id"].astype(int))
        val_conditions = set(validation["operating_condition_id"].astype(int))
        test_condition = int(plan.test_condition)
        train_recordings = set(train["recording_id"].astype(str))
        val_recordings = set(validation["recording_id"].astype(str))
        test_recordings = set(test["recording_id"].astype(str))
        source_windows = {
            name: set(
                zip(
                    frame["source_file"],
                    frame["window_start"].astype(int),
                    frame["window_end_exclusive"].astype(int),
                    strict=True,
                )
            )
            for name, frame in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            )
        }
        bearing_seen = bool(test_bearings & (train_bearings | val_bearings))
        condition_seen = test_condition in train_conditions | val_conditions
        expected_bearing, expected_condition = EXPOSURE_BY_PROTOCOL[plan.protocol]
        recording_overlap_train_test = len(train_recordings & test_recordings)
        recording_overlap_val_test = len(val_recordings & test_recordings)
        source_overlap = sum(
            len(source_windows[left] & source_windows[right])
            for left, right in (
                ("train", "validation"),
                ("train", "test"),
                ("validation", "test"),
            )
        )
        failures = []
        if not exact_match:
            failures.append("exact P4 test IDs differ")
        if bearing_seen != expected_bearing:
            failures.append(
                f"bearing exposure {bearing_seen} != expected {expected_bearing}"
            )
        if condition_seen != expected_condition:
            failures.append(
                f"condition exposure {condition_seen} != expected {expected_condition}"
            )
        if recording_overlap_train_test or recording_overlap_val_test:
            failures.append("recording overlap")
        if source_overlap:
            failures.append("source-window overlap")
        if any(len(values) == 0 for values in (plan.train, plan.validation, plan.test)):
            failures.append("empty split")
        rows.append(
            {
                "protocol": plan.protocol,
                "fold": plan.fold,
                "test_condition": context.load_to_condition[plan.test_condition],
                "train_windows": len(plan.train),
                "val_windows": len(plan.validation),
                "test_windows": len(plan.test),
                "train_recordings": len(train_recordings),
                "val_recordings": len(val_recordings),
                "test_recordings": len(test_recordings),
                "test_id_hash": id_hash(plan.test),
                "p4_test_id_hash": id_hash(np.asarray(sorted(p4_test))),
                "exact_test_match": exact_match,
                "bearing_overlap_train_test": len(test_bearings & train_bearings),
                "bearing_overlap_val_test": len(test_bearings & val_bearings),
                "condition_overlap_train_test": int(
                    test_condition in train_conditions
                ),
                "condition_overlap_val_test": int(
                    test_condition in val_conditions
                ),
                "recording_overlap_train_test": recording_overlap_train_test,
                "recording_overlap_val_test": recording_overlap_val_test,
                "source_window_overlap": source_overlap,
                "status": "PASS" if not failures else "FAIL",
                "bearing_seen_in_development": bearing_seen,
                "condition_seen_in_development": condition_seen,
                "exact_recordings_seen_in_development": bool(
                    test_recordings & (train_recordings | val_recordings)
                ),
                "failure_reasons": "; ".join(failures),
                "validation_condition": context.load_to_condition[
                    plan.validation_condition
                ],
                "train_condition_names": ";".join(
                    sorted(context.load_to_condition[value] for value in train_conditions)
                ),
                "val_condition_names": ";".join(
                    sorted(context.load_to_condition[value] for value in val_conditions)
                ),
            }
        )
    frame = pd.DataFrame(rows)
    leading = [column for column in MATCHED_AUDIT_COLUMNS if column in frame]
    return frame[leading + [column for column in frame if column not in leading]]


def generate_matched_test(
    context: LadderContext,
    natural_plans: list[SplitPlan] | None = None,
) -> dict[str, Any]:
    plans = build_matched_plans(context, natural_plans)
    audit = matched_audit(context, plans)
    if not audit["status"].eq("PASS").all():
        raise ValueError(
            f"Matched-test audit failed:\n"
            f"{audit.loc[audit['status'].ne('PASS'), ['protocol', 'fold', 'failure_reasons']].to_string(index=False)}"
        )

    manifest_root = context.root / MATCHED_MANIFEST_ROOT
    result_root = context.root / MATCHED_RESULT_ROOT
    index_rows = []
    for plan in plans:
        directory = manifest_root / plan.protocol.lower()
        samples_path = directory / f"{plan.split_id}.samples.csv"
        json_path = directory / f"{plan.split_id}.json"
        frame, excluded_windows = _split_frame(context, plan)
        samples_hash = write_csv(samples_path, frame)
        summary = {
            "schema_version": 1,
            "protocol": plan.protocol,
            "split_id": plan.split_id,
            "fold": plan.fold,
            "test_condition": context.load_to_condition[plan.test_condition],
            "validation_condition": context.load_to_condition[
                plan.validation_condition
            ],
            "train_conditions": list(plan.train_conditions),
            "bearing_seen_in_development": plan.bearing_seen_in_development,
            "condition_seen_in_development": plan.condition_seen_in_development,
            "construction": plan.construction,
            "counts": {
                "train": len(plan.train),
                "validation": len(plan.validation),
                "test": len(plan.test),
            },
            "excluded_windows": excluded_windows,
            "test_id_hash": id_hash(plan.test),
            "p4_test_id_hash": plan.provenance["p4_test_id_hash"],
            "exact_test_match": id_hash(plan.test)
            == plan.provenance["p4_test_id_hash"],
            "split_assignment_sha256": plan.split_hash,
            "samples_file": samples_path.relative_to(context.root).as_posix(),
            "samples_sha256": samples_hash,
            "provenance": plan.provenance,
        }
        write_json(json_path, summary)
        index_rows.append(
            {
                "protocol": plan.protocol,
                "fold": plan.fold,
                "split_id": plan.split_id,
                "manifest_path": json_path.relative_to(context.root).as_posix(),
                "samples_path": samples_path.relative_to(context.root).as_posix(),
                "samples_sha256": samples_hash,
                "exact_test_match": True,
            }
        )
    write_csv(manifest_root / "manifest_index.csv", pd.DataFrame(index_rows))
    audit_path = write_csv(
        result_root / "matched_test_audit.csv",
        audit,
    )
    results_path = result_root / "matched_test_results.csv"
    if not results_path.exists():
        write_csv(results_path, pd.DataFrame(columns=MATCHED_RESULT_COLUMNS))
    write_json(
        result_root / "matched_test_generation_summary.json",
        {
            "status": "PASS",
            "manifest_count": len(plans),
            "audit_sha256": audit_path,
            "exact_p4_match_all": bool(audit["exact_test_match"].all()),
            "recording_overlap_all_zero": bool(
                audit["recording_overlap_train_test"].eq(0).all()
                and audit["recording_overlap_val_test"].eq(0).all()
            ),
            "source_window_overlap_all_zero": bool(
                audit["source_window_overlap"].eq(0).all()
            ),
        },
    )
    return {
        "status": "PASS",
        "manifest_count": len(plans),
        "audit_path": audit_path,
        "plans": plans,
        "audit": audit,
    }
