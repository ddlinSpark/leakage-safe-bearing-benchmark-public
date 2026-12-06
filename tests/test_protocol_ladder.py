from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from spindle_cnn.protocol_ladder.analysis import (
    compute_protocol_effects,
    render_figures,
    summarize_protocols,
)
from spindle_cnn.protocol_ladder.audit import audit_plan
from spindle_cnn.protocol_ladder.plans import (
    SplitPlan,
    stratified_recording_assignment,
)


def synthetic_samples() -> pd.DataFrame:
    classes = ["Healthy", "OuterRing", "InnerRing", "MultipleDamage"]
    bearings = {
        "Healthy": ["K001", "K002", "K003", "K004"],
        "OuterRing": ["KA01", "KA04", "KA08", "KA15"],
        "InnerRing": ["KI01", "KI04", "KI08", "KI14"],
        "MultipleDamage": ["KB23", "KB24", "KB25", "KB27"],
    }
    conditions = [
        ("N09_M07_F10", 0),
        ("N15_M01_F10", 1),
        ("N15_M07_F04", 2),
        ("N15_M07_F10", 3),
    ]
    rows = []
    window_id = 0
    for class_id, class_name in enumerate(classes):
        for bearing_id in bearings[class_name]:
            for condition, condition_id in conditions:
                for measurement in (1, 2):
                    recording_id = f"{bearing_id}__{condition}__m{measurement:02d}"
                    source_file = f"{condition}_{bearing_id}_{measurement}.mat"
                    for local_window in range(4):
                        start = local_window * 8192
                        rows.append(
                            {
                                "window_id": window_id,
                                "sample_id": f"window_{window_id:04d}",
                                "recording_id": recording_id,
                                "source_file": source_file,
                                "measurement": measurement,
                                "window_start": start,
                                "window_end_exclusive": start + 8192,
                                "bearing_id": bearing_id,
                                "bearing_record_id": len(rows),
                                "operating_condition": condition,
                                "operating_condition_id": condition_id,
                                "fault_class": class_name,
                                "fault_class_id": class_id,
                            }
                        )
                        window_id += 1
    return pd.DataFrame(rows)


def synthetic_context(samples: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(
        samples=samples,
        class_names=["Healthy", "OuterRing", "InnerRing", "MultipleDamage"],
        condition_to_load={
            "N09_M07_F10": 0,
            "N15_M01_F10": 1,
            "N15_M07_F04": 2,
            "N15_M07_F10": 3,
        },
        heldout_bearings=("K004", "KA15", "KI14", "KB27"),
        models=["raw_cnn", "cwt_cnn", "cwt_gru"],
        config={
            "bootstrap": {
                "samples": 100,
                "seed": 2024,
                "confidence_level": 0.95,
            }
        },
    )


def indices(samples: pd.DataFrame, predicate: pd.Series) -> np.ndarray:
    return np.flatnonzero(predicate.to_numpy()).astype(np.int64)


def test_p1_assignment_is_recording_safe_and_class_stratified() -> None:
    samples = synthetic_samples()
    assignment = stratified_recording_assignment(
        samples,
        fractions={"train": 0.7, "validation": 0.15, "test": 0.15},
        split_seed=42,
    )
    split_by_recording = dict(
        zip(assignment["recording_id"], assignment["split"], strict=True)
    )
    membership = samples["recording_id"].map(split_by_recording)
    plan = SplitPlan(
        protocol="P1",
        split_id="p1_split_test",
        condition_fold=None,
        split_seed=42,
        train=indices(samples, membership.eq("train")),
        validation=indices(samples, membership.eq("validation")),
        test=indices(samples, membership.eq("test")),
        train_conditions=(0, 1, 2, 3),
        validation_conditions=(0, 1, 2, 3),
        test_conditions=(0, 1, 2, 3),
        held_out_bearings=(),
        construction="test",
    )
    audit = audit_plan(synthetic_context(samples), plan)
    assert audit["status"] == "PASS"
    assert audit["recording_overlap"] == 0
    assert audit["source_window_overlap"] == 0
    assert audit["class_distribution_status"] == "PASS"
    assert assignment.groupby(["fault_class_id", "split"]).size().notna().all()
    per_split = {
        name: set(samples.iloc[values]["fault_class_id"])
        for name, values in (
            ("train", plan.train),
            ("validation", plan.validation),
            ("test", plan.test),
        )
    }
    assert all(values == set(range(4)) for values in per_split.values())


def test_bearing_condition_and_joint_audits_enforce_only_their_isolation() -> None:
    samples = synthetic_samples()
    context = synthetic_context(samples)
    heldout = {"K004", "KA15", "KI14", "KB27"}
    validation = {"K003", "KA08", "KI08", "KB25"}

    p2 = SplitPlan(
        protocol="P2",
        split_id="p2_test",
        condition_fold=None,
        split_seed=42,
        train=indices(
            samples,
            ~samples["bearing_id"].isin(heldout | validation),
        ),
        validation=indices(samples, samples["bearing_id"].isin(validation)),
        test=indices(samples, samples["bearing_id"].isin(heldout)),
        train_conditions=(0, 1, 2, 3),
        validation_conditions=(0, 1, 2, 3),
        test_conditions=(0, 1, 2, 3),
        held_out_bearings=tuple(sorted(heldout)),
        construction="test",
    )
    p2_audit = audit_plan(context, p2)
    assert p2_audit["status"] == "PASS"
    assert p2_audit["bearing_overlap"] == "0"
    assert p2_audit["condition_overlap"] == "allowed"

    p3 = SplitPlan(
        protocol="P3",
        split_id="p3_test",
        condition_fold=0,
        split_seed=None,
        train=indices(samples, samples["operating_condition_id"].isin([2, 3])),
        validation=indices(samples, samples["operating_condition_id"].eq(1)),
        test=indices(samples, samples["operating_condition_id"].eq(0)),
        train_conditions=(2, 3),
        validation_conditions=(1,),
        test_conditions=(0,),
        held_out_bearings=(),
        construction="test",
    )
    p3_audit = audit_plan(context, p3)
    assert p3_audit["status"] == "PASS"
    assert p3_audit["bearing_overlap"] == "allowed"
    assert p3_audit["condition_overlap"] == "0"

    fitting = ~samples["bearing_id"].isin(heldout)
    p4 = SplitPlan(
        protocol="P4",
        split_id="p4_test",
        condition_fold=0,
        split_seed=None,
        train=indices(
            samples,
            fitting & samples["operating_condition_id"].isin([2, 3]),
        ),
        validation=indices(
            samples,
            fitting & samples["operating_condition_id"].eq(1),
        ),
        test=indices(
            samples,
            samples["bearing_id"].isin(heldout)
            & samples["operating_condition_id"].eq(0),
        ),
        train_conditions=(2, 3),
        validation_conditions=(1,),
        test_conditions=(0,),
        held_out_bearings=tuple(sorted(heldout)),
        construction="test",
    )
    p4_audit = audit_plan(context, p4)
    assert p4_audit["status"] == "PASS"
    assert p4_audit["bearing_overlap"] == "0"
    assert p4_audit["condition_overlap"] == "0"
    assert p4_audit["recording_overlap"] == 0
    assert p4_audit["coverage_status"] == "PASS (canonical eligible subset)"


def synthetic_full_results() -> pd.DataFrame:
    rows = []
    for protocol, splits in (
        ("P1", [f"p1_split_{index}" for index in range(1, 5)]),
        ("P2", ["p2_canonical_bearing_holdout"]),
        ("P3", [f"p3_condition_fold_{index}" for index in range(4)]),
        ("P4", [f"p4_condition_fold_{index}" for index in range(4)]),
    ):
        for split_id in splits:
            fold = int(split_id[-1]) if protocol in {"P3", "P4"} else "NA"
            for model_index, model in enumerate(("raw_cnn", "cwt_cnn", "cwt_gru")):
                for seed in (42, 123):
                    score = (
                        0.85
                        - 0.05 * int(protocol[1:])
                        - 0.02 * model_index
                        + 0.001 * seed
                    )
                    rows.append(
                        {
                            "protocol": protocol,
                            "protocol_label": protocol,
                            "split_id": split_id,
                            "condition_fold": fold,
                            "model_seed": seed,
                            "model": model,
                            "macro_f1": score,
                            "accuracy": score - 0.03,
                            "balanced_accuracy": score - 0.02,
                            "status": "success",
                        }
                    )
    return pd.DataFrame(rows)


def test_summaries_effects_and_figures_are_generated(tmp_path) -> None:
    context = synthetic_context(synthetic_samples())
    results = synthetic_full_results()
    summary = summarize_protocols(results)
    comparisons = compute_protocol_effects(results, context)
    assert len(summary) == 12
    observed_counts = summary.groupby("protocol")["evaluations"].first().to_dict()
    assert observed_counts == {"P1": 8, "P2": 2, "P3": 8, "P4": 8}
    assert set(zip(comparisons["protocol_a"], comparisons["protocol_b"])) == {
        ("P1", "P2"),
        ("P1", "P3"),
        ("P1", "P4"),
        ("P2", "P4"),
        ("P3", "P4"),
    }
    assert set(comparisons["metric"]) == {"macro_f1", "accuracy"}
    paths = render_figures(summary, comparisons, tmp_path)
    assert len(paths) == 6
    assert {path.suffix for path in paths} == {".png", ".pdf"}
    assert all(path.stat().st_size > 0 for path in paths)
