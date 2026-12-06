from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from spindle_cnn.protocol_ladder.matched_design import (
    MATCHED_RESULT_COLUMNS,
    build_matched_plans,
    matched_audit,
)
from spindle_cnn.protocol_ladder.matched_execution import canonical_p4_raw_reuse
from spindle_cnn.protocol_ladder.plans import SplitPlan
from test_protocol_ladder import indices, synthetic_samples


def matched_context() -> SimpleNamespace:
    samples = synthetic_samples()
    return SimpleNamespace(
        samples=samples,
        folds=[0, 1, 2, 3],
        load_to_condition={
            0: "N09_M07_F10",
            1: "N15_M01_F10",
            2: "N15_M07_F04",
            3: "N15_M07_F10",
        },
        heldout_bearings=("K004", "KA15", "KI14", "KB27"),
        output_dir=None,
        root=None,
    )


def natural_plans(context: SimpleNamespace) -> list[SplitPlan]:
    samples = context.samples
    heldout = set(context.heldout_bearings)
    fitting = ~samples["bearing_id"].isin(heldout)
    plans = [
        SplitPlan(
            protocol="P1",
            split_id="p1_split_1",
            condition_fold=None,
            split_seed=42,
            train=np.arange(100),
            validation=np.arange(100, 200),
            test=np.arange(200, 300),
            train_conditions=(0, 1, 2, 3),
            validation_conditions=(0, 1, 2, 3),
            test_conditions=(0, 1, 2, 3),
            held_out_bearings=(),
            construction="synthetic",
        )
    ]
    for fold in context.folds:
        remaining = [value for value in context.folds if value != fold]
        validation = remaining[fold % len(remaining)]
        train_conditions = tuple(value for value in remaining if value != validation)
        p3 = SplitPlan(
            protocol="P3",
            split_id=f"p3_condition_fold_{fold}",
            condition_fold=fold,
            split_seed=None,
            train=indices(samples, samples["operating_condition_id"].isin(train_conditions)),
            validation=indices(samples, samples["operating_condition_id"].eq(validation)),
            test=indices(samples, samples["operating_condition_id"].eq(fold)),
            train_conditions=train_conditions,
            validation_conditions=(validation,),
            test_conditions=(fold,),
            held_out_bearings=(),
            construction="synthetic",
        )
        p4 = SplitPlan(
            protocol="P4",
            split_id=f"p4_condition_fold_{fold}",
            condition_fold=fold,
            split_seed=None,
            train=indices(
                samples,
                fitting & samples["operating_condition_id"].isin(train_conditions),
            ),
            validation=indices(
                samples,
                fitting & samples["operating_condition_id"].eq(validation),
            ),
            test=indices(
                samples,
                samples["bearing_id"].isin(heldout)
                & samples["operating_condition_id"].eq(fold),
            ),
            train_conditions=train_conditions,
            validation_conditions=(validation,),
            test_conditions=(fold,),
            held_out_bearings=tuple(sorted(heldout)),
            construction="synthetic",
        )
        plans.extend([p3, p4])
    return plans


def plan_by_pair(
    context: SimpleNamespace,
):
    plans = build_matched_plans(context, natural_plans(context))
    return {
        (plan.protocol, plan.fold): plan
        for plan in plans
    }


def test_matched_test_exact_equality() -> None:
    context = matched_context()
    plans = build_matched_plans(context, natural_plans(context))
    audit = matched_audit(context, plans)
    assert audit["exact_test_match"].all()
    assert audit["test_id_hash"].eq(audit["p4_test_id_hash"]).all()


def test_p1_bearing_condition_seen() -> None:
    context = matched_context()
    plan = plan_by_pair(context)[("P1", 0)]
    assert plan.bearing_seen_in_development
    assert plan.condition_seen_in_development


def test_p2_bearing_unseen_condition_seen() -> None:
    context = matched_context()
    plan = plan_by_pair(context)[("P2", 0)]
    assert not plan.bearing_seen_in_development
    assert plan.condition_seen_in_development


def test_p3_bearing_seen_condition_unseen() -> None:
    context = matched_context()
    plan = plan_by_pair(context)[("P3", 0)]
    assert plan.bearing_seen_in_development
    assert not plan.condition_seen_in_development


def test_p4_bearing_condition_unseen() -> None:
    context = matched_context()
    plan = plan_by_pair(context)[("P4", 0)]
    assert not plan.bearing_seen_in_development
    assert not plan.condition_seen_in_development


def test_no_recording_overlap() -> None:
    context = matched_context()
    audit = matched_audit(context, build_matched_plans(context, natural_plans(context)))
    assert audit["recording_overlap_train_test"].eq(0).all()
    assert audit["recording_overlap_val_test"].eq(0).all()
    assert not audit["exact_recordings_seen_in_development"].any()


def test_no_source_window_overlap() -> None:
    context = matched_context()
    audit = matched_audit(context, build_matched_plans(context, natural_plans(context)))
    assert audit["source_window_overlap"].eq(0).all()


def test_p4_result_reuse(tmp_path) -> None:
    context = matched_context()
    context.output_dir = tmp_path / "protocol_ladder"
    context.output_dir.mkdir(parents=True)
    context.root = tmp_path
    plans = build_matched_plans(context, natural_plans(context))
    natural = pd.DataFrame(
        [
            {
                "protocol": "P4",
                "condition_fold": fold,
                "model": "raw_cnn",
                "model_seed": 42,
                "macro_f1": 0.2 + fold * 0.01,
                "accuracy": 0.3,
                "balanced_accuracy": 0.3,
                "val_best_macro_f1": 0.8,
                "selected_epoch": 5,
                "runtime_seconds": 4.0,
                "git_commit": "abc",
                "config_path": "config.json",
                "train_samples": 10,
                "val_samples": 5,
                "train_loss": 0.5,
                "run_id": f"p4-{fold}",
            }
            for fold in context.folds
        ]
    )
    reused = canonical_p4_raw_reuse(context, plans, natural)
    assert len(reused) == 4
    assert all(row["status"] == "reused_canonical" for row in reused)
    assert all(row["checkpoint_path"] == "NA" for row in reused)


def test_matched_registry_schema() -> None:
    required = {
        "protocol",
        "fold",
        "model",
        "model_seed",
        "test_condition",
        "bearing_seen_in_development",
        "condition_seen_in_development",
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
    }
    assert required.issubset(MATCHED_RESULT_COLUMNS)
