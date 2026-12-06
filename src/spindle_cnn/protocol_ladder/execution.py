"""Controlled smoke, pilot, and full training stages for the protocol ladder."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from ..datasets.splits import set_global_seed
from ..models.registry import METHODS, build_model
from ..public_benchmark.cwru_data import load_cwru_cache
from ..training.runner import WindowSet, evaluate_model, predict, train_model
from .audit import split_audit_frame
from .constants import (
    MODEL_LABELS,
    PROTOCOL_RESULT_COLUMNS,
    STAGE_TRAINING_RUNS,
)
from .io import read_json, sha256_file, write_csv, write_json
from .metadata import LadderContext, load_ladder_context
from .plans import SplitPlan, build_protocol_plans


def _git_provenance(root: Path) -> dict[str, Any]:
    import subprocess

    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else ""

    return {
        "git_commit": run("rev-parse", "HEAD") or "unknown",
        "git_dirty": bool(run("status", "--porcelain")),
    }


def _load_results(context: LadderContext) -> pd.DataFrame:
    path = context.output_dir / "protocol_ladder_results.csv"
    if not path.is_file():
        return pd.DataFrame(columns=PROTOCOL_RESULT_COLUMNS)
    return pd.read_csv(path)


def _ensure_successful(row: pd.Series) -> bool:
    return str(row.get("status", "")).lower() == "success"


def _verify_prepared_artifacts(
    context: LadderContext,
    plans: list[SplitPlan],
) -> pd.DataFrame:
    audit_path = context.output_dir / "split_audit.csv"
    if not audit_path.is_file():
        raise FileNotFoundError(
            "Protocol ladder is not prepared. Run `spindle-protocol-ladder prepare` first."
        )
    audit = pd.read_csv(audit_path)
    if not audit["status"].astype(str).eq("PASS").all():
        raise RuntimeError("Frozen split audit contains FAIL rows; training is blocked")
    audit_by_id = audit.set_index("split_id")
    for plan in plans:
        if plan.split_id not in audit_by_id.index:
            raise ValueError(f"Missing split audit row for {plan.split_id}")
        if str(audit_by_id.loc[plan.split_id, "status"]) != "PASS":
            raise RuntimeError(f"Split {plan.split_id} failed audit")
        manifest_dir = context.output_dir / "manifests" / plan.protocol.lower()
        manifest_path = manifest_dir / f"{plan.split_id}.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing frozen split manifest: {manifest_path}")
        manifest = read_json(manifest_path)
        if str(manifest["split_assignment_sha256"]) != plan.split_hash:
            raise ValueError(
                f"Frozen manifest for {plan.split_id} does not match the deterministic split"
            )
        samples_path = context.root / manifest["samples_file"]
        if not samples_path.is_file():
            raise FileNotFoundError(samples_path)
        if sha256_file(samples_path) != manifest["samples_sha256"]:
            raise ValueError(f"Sample manifest hash mismatch: {samples_path}")
    return audit


def _target_runs(
    context: LadderContext,
    plans: list[SplitPlan],
    stage: str,
) -> list[tuple[SplitPlan, str, int]]:
    plan_by_id = {plan.split_id: plan for plan in plans}
    if stage in STAGE_TRAINING_RUNS:
        targets: list[tuple[SplitPlan, str, int]] = []
        for protocol, split_id, method, seed in STAGE_TRAINING_RUNS[stage]:
            if method not in context.models:
                raise ValueError(f"Stage {stage} requests unexpected model {method}")
            targets.append((plan_by_id[split_id], method, int(seed)))
        return targets
    if stage == "full":
        return [
            (plan, method, seed)
            for plan in plans
            if plan.protocol != "P4"
            for method in context.models
            for seed in context.model_seeds
        ]
    raise ValueError(f"Unknown stage: {stage}")


def _run_key(row: Any) -> tuple[str, str, str, int]:
    return (
        str(row.protocol),
        str(row.split_id),
        str(row.model),
        int(row.model_seed),
    )


def _resolve_device(context: LadderContext) -> torch.device:
    requested = str(context.training.get("device", "cpu"))
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _run_one(
    context: LadderContext,
    data: Any,
    plan: SplitPlan,
    method: str,
    model_seed: int,
    *,
    device: torch.device,
    provenance: dict[str, Any],
    dataset_hash: str,
    run_root: Path | None = None,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = METHODS[method]
    training = context.training
    run_id = (
        f"protocol_ladder__{plan.protocol.lower()}__{plan.split_id}__"
        f"{method}__s{model_seed}__{plan.split_hash[:10]}"
    )
    run_root = context.output_dir / "runs" if run_root is None else run_root
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "checkpoint.pt"
    run_config = {
        "schema_version": 1,
        "experiment_type": "protocol_ladder",
        "protocol": plan.protocol,
        "protocol_label": plan.label,
        "split_id": plan.split_id,
        "condition_fold": plan.condition_fold,
        "split_seed": plan.split_seed,
        "model_seed": model_seed,
        "model": method,
        "model_key": spec.model_key,
        "split_hash": plan.split_hash,
        "dataset_hash": dataset_hash,
        "dataset_cache": context.cache_path.relative_to(context.root).as_posix(),
        "training": training,
        "preprocessing": {
            "source": "canonical cache",
            "normalization": "per-window, per-channel z-score",
            "normalization_fit_scope": "none; deterministic within-window transform",
            "cwt": "deterministic per-window magnitude CWT",
            "augmentation": "canonical WindowSet train-only policy",
            "test_used_for_tuning": False,
        },
        "provenance": provenance,
        "checkpoint_path": checkpoint_path.relative_to(context.root).as_posix(),
        **dict(extra_config or {}),
    }
    write_json(config_path, run_config)

    set_global_seed(model_seed, deterministic=bool(training.get("deterministic", True)))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    state = train_model(
        data,
        plan.train,
        data.labels[plan.train],
        np.ones(len(plan.train), dtype=np.float32),
        plan.validation,
        spec,
        epochs=int(training["epochs"]),
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        patience=int(training["patience"]),
        num_workers=int(training["num_workers"]),
        device=device,
        seed=model_seed,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime_seconds = time.perf_counter() - start
    peak_gpu_memory_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )

    torch.save(
        {
            "state_dict": state.model.state_dict(),
            "temperature": state.temperature,
            "best_epoch": state.best_epoch,
            "model_seed": model_seed,
            "split_hash": plan.split_hash,
        },
        checkpoint_path,
    )
    (
        raw_metrics,
        _,
        logits,
        labels,
        predictions,
        timing,
    ) = evaluate_model(
        state,
        data,
        plan.test,
        batch_size=int(training["batch_size"]),
        num_workers=int(training["num_workers"]),
        device=device,
    )
    np.savez_compressed(
        run_dir / "predictions.npz",
        logits=logits,
        labels=labels,
        predictions=predictions,
    )
    checkpoint_payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    replay_model = build_model(
        spec.model_key,
        num_classes=int(data.labels.max()) + 1,
        raw_channels=data.raw.shape[1],
        image_channels=data.cwt.shape[1],
    ).to(device)
    replay_model.load_state_dict(checkpoint_payload["state_dict"])
    replay_loader = DataLoader(
        WindowSet(data, plan.test, data.labels[plan.test]),
        batch_size=int(training["batch_size"]) * 2,
        shuffle=False,
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    replay_logits_first, replay_labels, _ = predict(replay_model, replay_loader, device)
    replay_logits_second, _, _ = predict(replay_model, replay_loader, device)
    replay_deterministic = bool(
        np.array_equal(replay_logits_first, replay_logits_second)
        and np.array_equal(replay_labels, labels)
        and np.allclose(replay_logits_first, logits, rtol=0.0, atol=1e-7)
    )
    if not replay_deterministic:
        raise RuntimeError(f"Checkpoint replay was not deterministic for {run_id}")
    write_csv(run_dir / "training_history.csv", pd.DataFrame(state.history))
    balanced_accuracy = float(balanced_accuracy_score(labels, predictions))
    reproduced_macro_f1 = float(
        f1_score(labels, predictions, average="macro", zero_division=0)
    )
    reproduced_accuracy = float(accuracy_score(labels, predictions))
    metrics_reproduced = bool(
        np.isclose(reproduced_macro_f1, raw_metrics["macro_f1"], atol=1e-8)
        and np.isclose(reproduced_accuracy, raw_metrics["accuracy"], atol=1e-8)
    )
    if not metrics_reproduced:
        raise RuntimeError(f"Saved predictions do not reproduce metrics for {run_id}")
    logits_finite = bool(np.isfinite(logits).all())
    if not logits_finite:
        raise ValueError(f"Non-finite logits for {run_id}")
    prediction_class_count = int(np.unique(predictions).size)
    all_one_class = prediction_class_count == 1
    warnings = (
        ["all predictions collapse to one class"] if all_one_class else []
    )
    if not all(
        math.isfinite(float(value))
        for value in (
            raw_metrics["macro_f1"],
            raw_metrics["accuracy"],
            balanced_accuracy,
            state.last_train_loss,
        )
    ):
        raise ValueError(f"Non-finite metrics or loss for {run_id}")
    row = {
        "protocol": plan.protocol,
        "protocol_label": plan.label,
        "split_id": plan.split_id,
        "condition_fold": (
            "NA" if plan.condition_fold is None else int(plan.condition_fold)
        ),
        "held_out_condition": plan.held_out_condition or "NA",
        "held_out_bearings": ";".join(plan.held_out_bearings) or "NA",
        "split_seed": "NA" if plan.split_seed is None else int(plan.split_seed),
        "model_seed": int(model_seed),
        "model": method,
        "model_label": MODEL_LABELS[method],
        "config_path": config_path.relative_to(context.root).as_posix(),
        "checkpoint_path": checkpoint_path.relative_to(context.root).as_posix(),
        "macro_f1": float(raw_metrics["macro_f1"]),
        "accuracy": float(raw_metrics["accuracy"]),
        "balanced_accuracy": balanced_accuracy,
        "train_samples": int(len(plan.train)),
        "val_samples": int(len(plan.validation)),
        "test_samples": int(len(plan.test)),
        "selected_epoch": int(state.best_epoch),
        "runtime_seconds": float(runtime_seconds),
        "git_commit": str(provenance["git_commit"]),
        "status": "success",
        "run_id": run_id,
        "failure_reason": "",
        "split_hash": plan.split_hash,
        "dataset_hash": dataset_hash,
        "source": "protocol_ladder",
        "train_loss": float(state.last_train_loss),
        "val_best_macro_f1": float(state.best_val_f1),
        "_inference_time_ms": float(timing["inference_time_ms"]),
        "_peak_gpu_memory_mb": peak_gpu_memory_mb,
        "_replay_deterministic": replay_deterministic,
        "_metrics_reproduced": metrics_reproduced,
        "_logits_finite": logits_finite,
        "_prediction_class_count": prediction_class_count,
        "_all_predictions_one_class": all_one_class,
        "_warnings": warnings,
    }
    write_json(
        run_dir / "metrics.json",
        {
            key: value
            for key, value in row.items()
            if not key.startswith("_")
        }
        | {
            "training_diagnostics": {
                "peak_gpu_memory_mb": peak_gpu_memory_mb,
                "checkpoint_replay_deterministic": replay_deterministic,
                "metrics_reproduced": metrics_reproduced,
                "logits_finite": logits_finite,
                "prediction_class_count": prediction_class_count,
                "all_predictions_one_class": all_one_class,
                "warnings": warnings,
            }
        },
    )
    return row


def _append_result(context: LadderContext, row: dict[str, Any]) -> None:
    path = context.output_dir / "protocol_ladder_results.csv"
    existing = _load_results(context)
    row_frame = pd.DataFrame([row])
    for column in PROTOCOL_RESULT_COLUMNS:
        if column not in row_frame:
            row_frame[column] = np.nan
    row_frame = row_frame.loc[:, PROTOCOL_RESULT_COLUMNS]
    combined = pd.concat([existing.loc[:, PROTOCOL_RESULT_COLUMNS], row_frame])
    combined = combined.drop_duplicates(
        ["protocol", "split_id", "model", "model_seed", "split_hash"],
        keep="last",
    )
    write_csv(path, combined)


def _pilot_report(
    context: LadderContext,
    plans: list[SplitPlan],
    audit: pd.DataFrame,
) -> Path:
    results = _load_results(context)
    pilot_keys = {
        ("P1", "p1_split_1", "raw_cnn", 42),
        ("P2", "p2_canonical_bearing_holdout", "raw_cnn", 42),
        ("P3", "p3_condition_fold_0", "raw_cnn", 42),
    }
    successful = {
        _run_key(row)
        for row in results.itertuples(index=False)
        if _ensure_successful(pd.Series(row._asdict()))
    }
    missing = sorted(pilot_keys - successful)
    p4 = results.loc[
        results["protocol"].astype(str).eq("P4")
        & results["model"].astype(str).eq("raw_cnn")
        & results["model_seed"].eq(42)
    ]
    audit_by_id = audit.set_index("split_id")
    checks: list[tuple[str, bool, str]] = [
        ("P1/P2/P3 pilot rows complete", not missing, f"missing={missing}"),
        (
            "Canonical P4 pilot rows present",
            len(p4) == len(context.folds),
            f"rows={len(p4)}, expected={len(context.folds)}",
        ),
        ("Split leakage audits", audit["status"].eq("PASS").all(), "all frozen audits PASS"),
    ]
    for split_id in (
        "p1_split_1",
        "p2_canonical_bearing_holdout",
        "p3_condition_fold_0",
    ):
        row = audit_by_id.loc[split_id]
        checks.append(
            (
                f"{split_id} test size",
                int(row["test_windows"]) >= 50,
                f"{int(row['test_windows'])} windows",
            )
        )
        checks.append(
            (
                f"{split_id} class distribution",
                str(row["class_distribution_status"]) == "PASS",
                str(row["class_distribution_status"]),
            )
        )
    pilot_results = results.loc[
        results.apply(
            lambda row: _run_key(row) in pilot_keys,
            axis=1,
        )
    ]
    finite = bool(
        pilot_results[
            ["macro_f1", "accuracy", "balanced_accuracy", "train_loss"]
        ]
        .apply(pd.to_numeric, errors="coerce")
        .notna()
        .all()
        .all()
    )
    checks.append(("Finite metrics and loss", finite, "all pilot numeric fields finite"))
    plausibility = bool(
        pilot_results[["macro_f1", "accuracy", "balanced_accuracy"]]
        .apply(pd.to_numeric, errors="coerce")
        .stack()
        .between(0.0, 1.0)
        .all()
    )
    checks.append(("Metric range", plausibility, "all scores in [0, 1]"))
    status = "PASS" if all(passed for _, passed, _ in checks) else "REVIEW"
    path = context.output_dir / "PROTOCOL_LADDER_PILOT_REPORT.md"
    lines = [
        "# Protocol Ladder Pilot Report",
        "",
        f"Pilot status: **{status}**",
        "",
        "The pilot uses Raw 1D-CNN with seed 42 for P1, P2, P3, and the existing P4 "
        "canonical result for all four condition folds. No CWT model has been trained.",
        "",
        "## QA checks",
        "",
        "| Check | Status | Evidence |",
        "| --- | --- | --- |",
        *[
            f"| {name} | {'PASS' if passed else 'FAIL'} | {evidence.replace('|', '/')} |"
            for name, passed, evidence in checks
        ],
        "",
        "## Pilot scores",
        "",
    ]
    if not pilot_results.empty:
        lines.extend(
            [
                "| Protocol | Split | Macro-F1 | Accuracy | Balanced Accuracy | Epochs |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
                *[
                    f"| {row.protocol} | {row.split_id} | {float(row.macro_f1):.4f} | "
                    f"{float(row.accuracy):.4f} | {float(row.balanced_accuracy):.4f} | "
                    f"{int(row.selected_epoch)} |"
                    for row in pilot_results.sort_values(
                        ["protocol", "split_id"]
                    ).itertuples(index=False)
                ],
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation boundary",
            "",
            "The pilot checks engineering correctness and result plausibility only. "
            "It is not a protocol-effect claim and must not be inserted into the "
            "manuscript before the complete matrix is reviewed.",
            "",
            "The full matrix may start only after the status is **PASS** and a human "
            "has reviewed this report.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _execute_protocol_ladder(
    *,
    stage: str,
    dry_run: bool = False,
    allow_dirty: bool = False,
    root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    context = load_ladder_context(
        root=Path.cwd() if root is None else root,
        config_path=config_path,
    )
    plans = build_protocol_plans(context)
    audit = _verify_prepared_artifacts(context, plans)
    targets = _target_runs(context, plans, stage)
    if dry_run:
        return {
            "stage": stage,
            "dry_run": True,
            "target_runs": len(targets),
            "targets": [
                {
                    "protocol": plan.protocol,
                    "split_id": plan.split_id,
                    "model": method,
                    "model_seed": seed,
                }
                for plan, method, seed in targets
            ],
        }

    if stage == "full":
        pilot_path = context.output_dir / "PROTOCOL_LADDER_PILOT_REPORT.md"
        if not pilot_path.is_file():
            raise RuntimeError("Full stage refused: pilot report does not exist")
        pilot_text = pilot_path.read_text(encoding="utf-8")
        if "Pilot status: **PASS**" not in pilot_text:
            raise RuntimeError("Full stage refused: pilot status is not PASS")

    provenance = _git_provenance(context.root)
    if provenance["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Git worktree is dirty. Commit the frozen split artifacts or pass "
            "--allow-dirty for an explicitly exploratory run."
        )

    existing = _load_results(context)
    existing_success = {
        _run_key(row)
        for row in existing.itertuples(index=False)
        if _ensure_successful(pd.Series(row._asdict()))
    }
    pending = [
        target
        for target in targets
        if (target[0].protocol, target[0].split_id, target[1], target[2])
        not in existing_success
    ]
    if not pending:
        if stage == "pilot":
            _pilot_report(context, plans, audit)
        return {
            "stage": stage,
            "status": "already_complete",
            "executed": 0,
            "completed": len(targets),
        }

    dataset_hash = sha256_file(context.cache_path)
    data = load_cwru_cache(context.cache_path)
    device = _resolve_device(context)
    completed = 0
    for plan, method, seed in pending:
        row = _run_one(
            context,
            data,
            plan,
            method,
            seed,
            device=device,
            provenance=provenance,
            dataset_hash=dataset_hash,
        )
        _append_result(context, row)
        completed += 1
        print(
            f"[protocol-ladder] {plan.protocol} {plan.split_id} {method} "
            f"seed={seed} macro_f1={row['macro_f1']:.4f}"
        )

    if stage == "pilot":
        _pilot_report(context, plans, audit)
    if stage in {"smoke", "full"}:
        from .analysis import analyze_protocol_ladder

        analyze_protocol_ladder(context, partial=stage == "smoke")
    return {
        "stage": stage,
        "status": "complete",
        "executed": completed,
        "completed": len(targets),
    }


def execute_protocol_ladder(
    *,
    stage: str,
    dry_run: bool = False,
    allow_dirty: bool = False,
    root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    try:
        return _execute_protocol_ladder(
            stage=stage,
            dry_run=dry_run,
            allow_dirty=allow_dirty,
            root=root,
            config_path=config_path,
        )
    except Exception as exc:
        if stage == "smoke" and not dry_run:
            project_root = Path.cwd() if root is None else root
            output_dir = (
                project_root / "results" / "protocol_ladder"
                if config_path is None
                else project_root / "results" / "protocol_ladder"
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            path = output_dir / "PROTOCOL_LADDER_SMOKE_BLOCKER.md"
            path.write_text(
                "\n".join(
                    [
                        "# Protocol Ladder Smoke Blocker",
                        "",
                        "**Status: BLOCKED**",
                        "",
                        f"- Failure: `{type(exc).__name__}: {exc}`",
                        "- Matched-test pilot must not start.",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
        raise
