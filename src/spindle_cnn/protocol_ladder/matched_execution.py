"""Raw-CNN pilot execution for the matched-test factorial design."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

from ..evaluation.metrics import metrics_from_logits
from ..models.registry import build_model
from ..public_benchmark.cwru_data import load_cwru_cache
from ..training.runner import WindowSet, predict
from .constants import PROTOCOL_BY_ID
from .execution import _git_provenance, _resolve_device, _run_one
from .io import read_json, sha256_file, write_csv, write_json
from .matched_design import (
    MATCHED_MANIFEST_ROOT,
    MATCHED_RESULT_COLUMNS,
    MATCHED_RESULT_ROOT,
    MatchedPlan,
    build_matched_plans,
    id_hash,
    matched_audit,
)
from .metadata import LadderContext, load_ladder_context
from .plans import build_protocol_plans


def _load_matched_results(context: LadderContext) -> pd.DataFrame:
    path = context.root / MATCHED_RESULT_ROOT / "matched_test_results.csv"
    if not path.is_file():
        return pd.DataFrame(columns=MATCHED_RESULT_COLUMNS)
    return pd.read_csv(path)


def _append_matched_rows(
    context: LadderContext,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return
    existing = _load_matched_results(context)
    frame = pd.DataFrame(rows)
    for column in MATCHED_RESULT_COLUMNS:
        if column not in frame:
            frame[column] = np.nan
    frame = frame.loc[:, MATCHED_RESULT_COLUMNS + [
        column for column in frame if column not in MATCHED_RESULT_COLUMNS
    ]]
    combined = (
        frame.copy()
        if existing.empty
        else pd.concat([existing, frame], ignore_index=True)
    )
    combined = combined.drop_duplicates(
        ["protocol", "fold", "model", "model_seed"],
        keep="last",
    )
    write_csv(
        context.root / MATCHED_RESULT_ROOT / "matched_test_results.csv",
        combined,
    )


def _verify_frozen_matched_manifests(
    context: LadderContext,
    plans: list[MatchedPlan],
) -> pd.DataFrame:
    audit_path = context.root / MATCHED_RESULT_ROOT / "matched_test_audit.csv"
    if not audit_path.is_file():
        raise FileNotFoundError(
            "Matched-test manifests are not generated. Run `matched-generate` first."
        )
    audit = pd.read_csv(audit_path)
    if not audit["status"].astype(str).eq("PASS").all():
        raise RuntimeError("Matched-test audit contains FAIL rows")
    for plan in plans:
        path = (
            context.root
            / MATCHED_MANIFEST_ROOT
            / plan.protocol.lower()
            / f"{plan.split_id}.json"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        manifest = read_json(path)
        if str(manifest["split_assignment_sha256"]) != plan.split_hash:
            raise ValueError(f"Matched manifest mismatch: {plan.split_id}")
        if not bool(manifest["exact_test_match"]):
            raise ValueError(f"Matched test differs from P4: {plan.split_id}")
        samples_path = context.root / manifest["samples_file"]
        if sha256_file(samples_path) != manifest["samples_sha256"]:
            raise ValueError(
                f"Matched sample manifest hash mismatch: {plan.split_id}"
            )
    return audit


def canonical_p4_raw_reuse(
    context: LadderContext,
    plans: list[MatchedPlan],
    natural_results: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    if natural_results is None:
        natural_results = pd.read_csv(
            context.output_dir / "protocol_ladder_results.csv"
        )
    p4 = natural_results.loc[
        natural_results["protocol"].astype(str).eq("P4")
        & natural_results["model"].astype(str).eq("raw_cnn")
        & pd.to_numeric(natural_results["model_seed"], errors="coerce").eq(42)
    ].copy()
    if len(p4) != len(context.folds):
        raise ValueError(
            f"Expected {len(context.folds)} canonical Raw CNN P4 rows, found {len(p4)}"
        )
    matched_p4 = {
        plan.fold: plan for plan in plans if plan.protocol == "P4"
    }
    rows: list[dict[str, Any]] = []
    for row in p4.itertuples(index=False):
        fold = int(row.condition_fold)
        plan = matched_p4[fold]
        rows.append(
            {
                "protocol": "P4",
                "fold": fold,
                "model": "raw_cnn",
                "model_seed": 42,
                "test_condition": context.load_to_condition[plan.test_condition],
                "bearing_seen_in_development": False,
                "condition_seen_in_development": False,
                "exact_recordings_seen_in_development": False,
                "test_windows": len(plan.test),
                "test_id_hash": id_hash(plan.test),
                "macro_f1": float(row.macro_f1),
                "accuracy": float(row.accuracy),
                "balanced_accuracy": float(row.balanced_accuracy),
                "best_val_macro_f1": float(row.val_best_macro_f1),
                "selected_epoch": int(row.selected_epoch),
                "runtime_seconds": float(row.runtime_seconds),
                "checkpoint_path": "NA",
                "git_commit": str(row.git_commit),
                "status": "reused_canonical",
                "config_path": str(row.config_path),
                "train_windows": int(row.train_samples),
                "val_windows": int(row.val_samples),
                "train_loss": float(row.train_loss),
                "warnings": "",
                "canonical_run_id": str(row.run_id),
            }
        )
    return sorted(rows, key=lambda item: item["fold"])


def _evaluate_p3_full_test(
    context: LadderContext,
    data: Any,
    plan: MatchedPlan,
    row: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    row = dict(row._asdict()) if hasattr(row, "_asdict") else dict(row)
    best_val_macro_f1 = float(
        row.get("val_best_macro_f1", row.get("best_val_macro_f1"))
    )
    if plan.full_test is None:
        raise ValueError("P3 matched plan has no natural full-test indices")
    checkpoint_path = context.root / str(row["checkpoint_path"])
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model = build_model(
        "raw_cnn",
        num_classes=int(data.labels.max()) + 1,
        raw_channels=data.raw.shape[1],
        image_channels=data.cwt.shape[1],
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    loader = DataLoader(
        WindowSet(data, plan.full_test, data.labels[plan.full_test]),
        batch_size=int(context.training["batch_size"]) * 2,
        shuffle=False,
        num_workers=int(context.training["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    logits, labels, _ = predict(model, loader, device)
    predictions = logits.argmax(axis=1)
    metrics = metrics_from_logits(logits, labels)
    output = {
        "protocol": "P3",
        "fold": plan.fold,
        "evaluation_mode": "natural_full_test",
        "model": "raw_cnn",
        "model_seed": 42,
        "test_condition": context.load_to_condition[plan.test_condition],
        "test_windows": len(plan.full_test),
        "test_id_hash": id_hash(plan.full_test),
        "macro_f1": float(metrics["macro_f1"]),
        "accuracy": float(metrics["accuracy"]),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "checkpoint_path": row["checkpoint_path"],
        "config_path": row["config_path"],
        "runtime_seconds": float(row["runtime_seconds"]),
        "selected_epoch": int(row["selected_epoch"]),
        "best_val_macro_f1": best_val_macro_f1,
        "git_commit": row["git_commit"],
        "status": "success",
    }
    run_dir = (context.root / str(row["config_path"])).parent
    np.savez_compressed(
        run_dir / "p3_full_test_predictions.npz",
        logits=logits,
        labels=labels,
        predictions=predictions,
    )
    return output


def execute_matched_pilot(
    *,
    allow_dirty: bool = False,
    root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    context = load_ladder_context(
        root=Path.cwd() if root is None else root,
        config_path=config_path,
    )
    smoke_report = context.output_dir / "SMOKE_TEST_REPORT.md"
    smoke_blocker = context.output_dir / "PROTOCOL_LADDER_SMOKE_BLOCKER.md"
    if smoke_blocker.exists():
        raise RuntimeError(f"Matched pilot refused; smoke blocker exists: {smoke_blocker}")
    if not smoke_report.is_file() or "**Status: PASS**" not in smoke_report.read_text(
        encoding="utf-8"
    ):
        raise RuntimeError("Matched pilot refused; smoke status is not PASS")

    natural_plans = build_protocol_plans(context)
    matched_plans = build_matched_plans(context, natural_plans)
    fresh_audit = matched_audit(context, matched_plans)
    if not fresh_audit["status"].eq("PASS").all():
        raise RuntimeError("Fresh matched-test audit did not pass")
    _verify_frozen_matched_manifests(context, matched_plans)

    provenance = _git_provenance(context.root)
    if provenance["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Matched pilot requires a clean worktree or explicit --allow-dirty"
        )
    existing = _load_matched_results(context)
    complete_existing = {
        (str(row.protocol), int(row.fold), str(row.model), int(row.model_seed))
        for row in existing.itertuples(index=False)
        if str(row.status) in {"success", "reused_canonical"}
    }

    p4_rows = canonical_p4_raw_reuse(context, matched_plans)
    p4_keys = {
        (str(row["protocol"]), int(row["fold"]), str(row["model"]), 42)
        for row in p4_rows
    }
    missing_p4 = p4_keys - complete_existing
    if missing_p4:
        _append_matched_rows(context, p4_rows)
        complete_existing |= p4_keys

    targets = [
        plan
        for plan in matched_plans
        if plan.protocol != "P4"
        and (plan.protocol, plan.fold, "raw_cnn", 42) not in complete_existing
    ]
    p3_plan_by_fold = {
        plan.fold: plan for plan in matched_plans if plan.protocol == "P3"
    }
    full_path = (
        context.root
        / MATCHED_RESULT_ROOT
        / "p3_full_test_results.csv"
    )
    existing_full = (
        pd.read_csv(full_path)
        if full_path.is_file() and full_path.stat().st_size
        else pd.DataFrame()
    )
    existing_full_keys = {
        (int(row.fold), str(row.model), int(row.model_seed))
        for row in existing_full.itertuples(index=False)
        if str(row.status) == "success"
    }
    existing_p3_rows = existing.loc[
        existing["protocol"].astype(str).eq("P3")
        & existing["model"].astype(str).eq("raw_cnn")
        & existing["model_seed"].eq(42)
        & existing["status"].astype(str).eq("success")
    ]
    missing_full = [
        row
        for row in existing_p3_rows.itertuples(index=False)
        if (int(row.fold), "raw_cnn", 42) not in existing_full_keys
    ]
    if targets or missing_full:
        dataset_hash = sha256_file(context.cache_path)
        data = load_cwru_cache(context.cache_path)
        device = _resolve_device(context)
        matched_runs = context.root / MATCHED_RESULT_ROOT / "runs"
        p3_full_rows: list[dict[str, Any]] = []
        for plan in targets:
            row = _run_one(
                context,
                data,
                plan,
                "raw_cnn",
                42,
                device=device,
                provenance=provenance,
                dataset_hash=dataset_hash,
                run_root=matched_runs,
                extra_config={
                    "matched_test_contract": {
                        "p4_test_id_hash": plan.provenance["p4_test_id_hash"],
                        "bearing_seen_in_development": (
                            plan.bearing_seen_in_development
                        ),
                        "condition_seen_in_development": (
                            plan.condition_seen_in_development
                        ),
                        "construction": plan.construction,
                    }
                },
            )
            matched_row = {
                "protocol": plan.protocol,
                "fold": plan.fold,
                "model": "raw_cnn",
                "model_seed": 42,
                "test_condition": context.load_to_condition[plan.test_condition],
                "bearing_seen_in_development": plan.bearing_seen_in_development,
                "condition_seen_in_development": plan.condition_seen_in_development,
                "exact_recordings_seen_in_development": False,
                "test_windows": len(plan.test),
                "test_id_hash": id_hash(plan.test),
                "macro_f1": row["macro_f1"],
                "accuracy": row["accuracy"],
                "balanced_accuracy": row["balanced_accuracy"],
                "best_val_macro_f1": row["val_best_macro_f1"],
                "selected_epoch": row["selected_epoch"],
                "runtime_seconds": row["runtime_seconds"],
                "checkpoint_path": row["checkpoint_path"],
                "git_commit": row["git_commit"],
                "status": "success",
                "config_path": row["config_path"],
                "train_windows": row["train_samples"],
                "val_windows": row["val_samples"],
                "train_loss": row["train_loss"],
                "warnings": ";".join(row.get("_warnings", [])),
                "run_id": row["run_id"],
            }
            _append_matched_rows(context, [matched_row])
            if plan.protocol == "P3":
                p3_full_rows.append(
                    _evaluate_p3_full_test(
                        context,
                        data,
                        plan,
                        row,
                        device=device,
                    )
                )
            print(
                f"[matched-pilot] {plan.protocol} fold={plan.fold} "
                f"macro_f1={matched_row['macro_f1']:.4f}"
            )
        for row in missing_full:
            plan = p3_plan_by_fold[int(row.fold)]
            normalized = row._asdict()
            p3_full_rows.append(
                _evaluate_p3_full_test(
                    context,
                    data,
                    plan,
                    normalized,
                    device=device,
                )
            )
            print(f"[matched-pilot] P3 fold={plan.fold} full-test evaluation resumed")
        if p3_full_rows:
            prior = (
                pd.read_csv(full_path)
                if full_path.is_file() and full_path.stat().st_size
                else pd.DataFrame()
            )
            incoming = pd.DataFrame(p3_full_rows)
            combined = (
                incoming.copy()
                if prior.empty
                else pd.concat([prior, incoming], ignore_index=True)
            ).drop_duplicates(
                ["protocol", "fold", "model", "model_seed"],
                keep="last",
            )
            write_csv(full_path, combined)

    from .matched_analysis import analyze_matched_pilot

    summary = analyze_matched_pilot(context)
    results = _load_matched_results(context)
    return {
        "status": "complete",
        "rows": len(results),
        "new_training_runs": len(targets),
        "p4_reused": len(p4_rows),
        "analysis": summary,
    }
