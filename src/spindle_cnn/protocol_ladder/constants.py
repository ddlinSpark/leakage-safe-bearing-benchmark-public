"""Fixed labels and output contracts for the protocol ladder."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProtocolDefinition:
    protocol: str
    label: str
    recording_isolated: bool
    bearing_isolated: bool
    condition_isolated: bool


PROTOCOL_DEFINITIONS = (
    ProtocolDefinition(
        "P1",
        "Recording-aware IID-like",
        recording_isolated=True,
        bearing_isolated=False,
        condition_isolated=False,
    ),
    ProtocolDefinition(
        "P2",
        "Bearing-disjoint",
        recording_isolated=True,
        bearing_isolated=True,
        condition_isolated=False,
    ),
    ProtocolDefinition(
        "P3",
        "Condition-disjoint",
        recording_isolated=True,
        bearing_isolated=False,
        condition_isolated=True,
    ),
    ProtocolDefinition(
        "P4",
        "Joint-disjoint",
        recording_isolated=True,
        bearing_isolated=True,
        condition_isolated=True,
    ),
)

PROTOCOL_BY_ID = {definition.protocol: definition for definition in PROTOCOL_DEFINITIONS}

MODEL_LABELS = {
    "raw_cnn": "Raw 1D-CNN",
    "cwt_cnn": "CWT 2D-CNN",
    "cwt_gru": "CWT-GRU",
}

PROTOCOL_RESULT_COLUMNS = [
    "protocol",
    "protocol_label",
    "split_id",
    "condition_fold",
    "held_out_condition",
    "held_out_bearings",
    "split_seed",
    "model_seed",
    "model",
    "model_label",
    "config_path",
    "checkpoint_path",
    "macro_f1",
    "accuracy",
    "balanced_accuracy",
    "train_samples",
    "val_samples",
    "test_samples",
    "selected_epoch",
    "runtime_seconds",
    "git_commit",
    "status",
    "run_id",
    "failure_reason",
    "split_hash",
    "dataset_hash",
    "source",
    "train_loss",
    "val_best_macro_f1",
]

SPLIT_AUDIT_COLUMNS = [
    "protocol",
    "split_id",
    "train_windows",
    "val_windows",
    "test_windows",
    "train_recordings",
    "val_recordings",
    "test_recordings",
    "train_bearings",
    "val_bearings",
    "test_bearings",
    "train_conditions",
    "val_conditions",
    "test_conditions",
    "bearing_overlap",
    "condition_overlap",
    "recording_overlap",
    "source_window_overlap",
    "status",
]

PAIRWISE_PROTOCOL_COMPARISONS = (
    ("P1", "P2"),
    ("P1", "P3"),
    ("P1", "P4"),
    ("P2", "P4"),
    ("P3", "P4"),
)

FOCUS_PROTOCOL_COMPARISONS = (
    ("P1", "P4"),
    ("P2", "P4"),
    ("P3", "P4"),
)

STAGE_TRAINING_RUNS = {
    "smoke": (("P1", "p1_split_1", "raw_cnn", 42),),
    "pilot": (
        ("P1", "p1_split_1", "raw_cnn", 42),
        ("P2", "p2_canonical_bearing_holdout", "raw_cnn", 42),
        ("P3", "p3_condition_fold_0", "raw_cnn", 42),
    ),
}
