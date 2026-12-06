"""Phase A-C preparation: metadata, manifests, and split leakage audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .audit import canonical_p4_reuse, split_audit_frame
from .constants import (
    MODEL_LABELS,
    PROTOCOL_BY_ID,
    PROTOCOL_DEFINITIONS,
    PROTOCOL_RESULT_COLUMNS,
)
from .io import read_json, sha256_file, write_csv, write_json
from .metadata import (
    LadderContext,
    build_bearing_eligibility,
    load_ladder_context,
    metadata_schema_frame,
)
from .plans import SplitPlan, build_protocol_plans


MANIFEST_SAMPLE_COLUMNS = [
    "sample_id",
    "recording_id",
    "source_file",
    "measurement",
    "window_start",
    "window_end_exclusive",
    "bearing_id",
    "bearing_record_id",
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


def _protocol_directory(context: LadderContext, protocol: str) -> Path:
    return context.output_dir / "manifests" / protocol.lower()


def write_split_manifest(
    context: LadderContext,
    plan: SplitPlan,
) -> tuple[dict[str, Any], dict[str, Any]]:
    assignment = pd.Series("unassigned", index=context.samples.index, dtype=object)
    assignment.iloc[plan.train] = "train"
    assignment.iloc[plan.validation] = "validation"
    assignment.iloc[plan.test] = "test"
    excluded_windows = int(assignment.eq("unassigned").sum())
    if excluded_windows and plan.protocol != "P4":
        raise ValueError(f"{plan.split_id} leaves windows unassigned")
    samples = context.samples.copy()
    samples["split"] = assignment.to_numpy()
    samples = samples.loc[samples["split"].ne("unassigned")].copy()
    samples = samples.loc[:, MANIFEST_SAMPLE_COLUMNS]
    samples = samples.sort_values(
        ["split", "bearing_id", "operating_condition_id", "measurement", "window_start"],
        kind="stable",
    ).reset_index(drop=True)

    directory = _protocol_directory(context, plan.protocol)
    csv_path = directory / f"{plan.split_id}.samples.csv"
    json_path = directory / f"{plan.split_id}.json"
    samples_sha256 = write_csv(csv_path, samples)
    counts = samples["split"].value_counts().to_dict()
    summary = {
        "schema_version": 1,
        "protocol": plan.protocol,
        "protocol_label": plan.label,
        "split_id": plan.split_id,
        "condition_fold": plan.condition_fold,
        "split_seed": plan.split_seed,
        "held_out_bearings": list(plan.held_out_bearings),
        "held_out_condition": plan.held_out_condition,
        "train_conditions": list(plan.train_conditions),
        "validation_conditions": list(plan.validation_conditions),
        "test_conditions": list(plan.test_conditions),
        "construction": plan.construction,
        "provenance": plan.provenance,
        "counts": {
            "train": int(counts.get("train", 0)),
            "validation": int(counts.get("validation", 0)),
            "test": int(counts.get("test", 0)),
        },
        "excluded_windows": excluded_windows,
        "split_assignment_sha256": plan.split_hash,
        "samples_file": csv_path.relative_to(context.root).as_posix(),
        "samples_sha256": samples_sha256,
        "samples_columns": MANIFEST_SAMPLE_COLUMNS,
    }
    manifest_sha256 = write_json(json_path, summary)
    index_row = {
        "protocol": plan.protocol,
        "split_id": plan.split_id,
        "condition_fold": (
            "NA" if plan.condition_fold is None else int(plan.condition_fold)
        ),
        "split_seed": "NA" if plan.split_seed is None else int(plan.split_seed),
        "manifest_path": json_path.relative_to(context.root).as_posix(),
        "samples_path": csv_path.relative_to(context.root).as_posix(),
        "manifest_sha256": manifest_sha256,
        "samples_sha256": samples_sha256,
        "status": "FROZEN",
    }
    return summary, index_row


def _markdown_table(frame: pd.DataFrame, columns: Iterable[str]) -> str:
    selected = frame.loc[:, list(columns)]
    header = "| " + " | ".join(str(column) for column in selected.columns) + " |"
    separator = "| " + " | ".join("---" for _ in selected.columns) + " |"
    body = [
        "| "
        + " | ".join(str(value).replace("|", "\\|") for value in row)
        + " |"
        for row in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *body])


def _historical_runtime_estimate(
    context: LadderContext,
    plans: list[SplitPlan],
) -> dict[str, Any]:
    raw = pd.read_csv(context.canonical_results_path)
    selected = raw.loc[
        raw["experiment_type"].astype(str).eq("main")
        & raw["method"].astype(str).isin(context.models)
    ]
    medians = {
        method: float(selected.loc[selected["method"].eq(method), "train_time_s"].median())
        for method in context.models
    }
    reference_train = float(
        selected.groupby("method")["train_windows"].median().median()
    )
    seconds = 0.0
    by_model: dict[str, float] = {method: 0.0 for method in context.models}
    for plan in plans:
        if plan.protocol == "P4":
            continue
        for method in context.models:
            scaled = medians[method] * (len(plan.train) / reference_train) ** 0.8
            by_model[method] += scaled * len(context.model_seeds)
            seconds += scaled * len(context.model_seeds)
    return {
        "method": "per-window empirical scaling",
        "formula": "canonical median train seconds * (planned_train_windows / canonical_train_windows)^0.8",
        "canonical_method_median_seconds": medians,
        "estimated_new_training_seconds": seconds,
        "estimated_new_training_seconds_low": seconds * 0.8,
        "estimated_new_training_seconds_high": seconds * 1.2,
        "estimated_new_training_minutes": seconds / 60,
        "estimated_new_training_minutes_low": seconds * 0.8 / 60,
        "estimated_new_training_minutes_high": seconds * 1.2 / 60,
        "estimated_seconds_by_model": by_model,
        "hardware": "local device recorded by canonical results; re-estimate after smoke test",
        "excludes": "smoke/pilot duplication, data loading, and final figure generation",
    }


def expected_run_contract(
    context: LadderContext,
    plans: list[SplitPlan],
) -> dict[str, Any]:
    split_counts = {
        protocol: sum(plan.protocol == protocol for plan in plans)
        for protocol in ("P1", "P2", "P3", "P4")
    }
    evaluations = {
        protocol: split_counts[protocol] * len(context.models) * len(context.model_seeds)
        for protocol in split_counts
    }
    new_training = sum(evaluations[protocol] for protocol in ("P1", "P2", "P3"))
    return {
        "split_counts": split_counts,
        "model_seeds": context.model_seeds,
        "models": context.models,
        "evaluations_per_protocol": evaluations,
        "new_training_runs": new_training,
        "reused_p4_runs": evaluations["P4"],
        "registered_evaluations_total": sum(evaluations.values()),
        "smoke_unique_new_runs": 1,
        "pilot_unique_new_runs": 3,
        "full_new_runs_after_smoke_and_pilot": new_training - 3,
    }


def _blocker_report(
    context: LadderContext,
    reason: str,
    audit: pd.DataFrame | None = None,
) -> Path:
    path = context.output_dir / "PROTOCOL_LADDER_BLOCKER_REPORT.md"
    lines = [
        "# Protocol Ladder Blocker Report",
        "",
        f"- Status: **BLOCKED**",
        f"- Git commit: `{_git_commit(context.root) or 'unavailable'}`",
        f"- Reason: {reason}",
        "",
        "No smoke, pilot, or full ladder training may start until this blocker is resolved.",
    ]
    if audit is not None and not audit.empty:
        failed = audit.loc[audit["status"].ne("PASS")]
        lines.extend(
            [
                "",
                "## Failed split audits",
                "",
                _markdown_table(
                    failed,
                    ["protocol", "split_id", "status", "failure_reasons"],
                ),
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _git_commit(root: Path) -> str:
    import subprocess

    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _build_stage_report(
    context: LadderContext,
    *,
    audit: pd.DataFrame,
    manifests: pd.DataFrame,
    eligibility: pd.DataFrame,
    runtime: dict[str, Any],
    run_contract: dict[str, Any],
    p4_run_index: pd.DataFrame,
) -> str:
    schema = metadata_schema_frame(context)
    p3 = audit.loc[audit["protocol"].eq("P3")]
    p3_display = p3.copy()
    p3_display["train_condition_names"] = p3_display["train_conditions"]
    p3_display["validation_condition_names"] = p3_display["val_conditions"]
    p3_display["test_condition_name"] = p3_display["test_conditions"]
    p4 = audit.loc[audit["protocol"].eq("P4")]
    all_pass = audit["status"].eq("PASS").all()
    lines = [
        "# Protocol Ladder: Split Construction Report",
        "",
        "**Stage status: Phase A-C complete. This is not a performance result report.**",
        "",
        "No model was trained during this stage. The split artifacts must be reviewed "
        "before the pilot is authorized.",
        "",
        "## Research Question",
        "",
        "How does reported bearing-diagnosis performance change as recording, bearing "
        "identity, and operating-condition isolation are progressively enforced?",
        "",
        "## Current metadata schema",
        "",
        _markdown_table(schema, ["field", "dtype", "description"]),
        "",
        "Canonical tensor fields are `raw`, `cwt`, `labels`, `loads`, `record_ids`, and "
        "`starts`. Source provenance is joined read-only from the raw audit cache fields "
        "`measurements` and `source_files`; equality of `labels`, `loads`, `record_ids`, "
        "and `starts` is verified. Windows are non-overlapping, 8192 samples with stride 8192.",
        "",
        "## Detected metadata",
        "",
        f"- Bearings ({context.samples['bearing_id'].nunique()}): "
        f"{', '.join(sorted(context.samples['bearing_id'].unique()))}",
        f"- Operating conditions ({context.samples['operating_condition'].nunique()}): "
        f"{', '.join(sorted(context.samples['operating_condition'].unique()))}",
        f"- Fault classes ({len(context.class_names)}): {', '.join(context.class_names)}",
        f"- Windows: {len(context.samples)}; recordings: "
        f"{context.samples['recording_id'].nunique()}",
        f"- Canonical model seeds: {', '.join(map(str, context.model_seeds))}",
        "- Note: the repository's canonical seed registry is used. The task text's "
        "illustrative seed list differs from the actual canonical config.",
        "",
        "## Protocol definitions",
        "",
        "| Protocol | Name | Recording isolated | Bearing isolated | Condition isolated |",
        "| --- | --- | ---: | ---: | ---: |",
        *[
            f"| {definition.protocol} | {definition.label} | "
            f"{'yes' if definition.recording_isolated else 'no'} | "
            f"{'yes' if definition.bearing_isolated else 'no'} | "
            f"{'yes' if definition.condition_isolated else 'no'} |"
            for definition in PROTOCOL_DEFINITIONS
        ],
        "",
        "## Split construction",
        "",
        "### P1 Recording-aware IID-like",
        "",
        "The unit of randomization is the complete `recording_id`. Four independent "
        "recording-level split replicates are generated with canonical seed values "
        f"{', '.join(str(value) for value in context.config['p1']['split_seeds'])}. "
        "Target fractions are 70/15/15 with class stratification. No recording can "
        "occur in more than one partition.",
        "",
        "### P2 Bearing-disjoint",
        "",
        f"Test bearings are read from the canonical config: "
        f"{', '.join(context.heldout_bearings)} (record IDs "
        f"{', '.join(map(str, context.heldout_record_ids))}). One remaining bearing per "
        "class is assigned to validation with the configured split seed; the other "
        "training-candidate bearings form train. All operating conditions remain "
        "available. No additional bearing folds are added.",
        "",
        "### P3 Condition-disjoint",
        "",
        _markdown_table(
            p3_display,
            [
                "split_id",
                "test_condition_name",
                "train_condition_names",
                "validation_condition_names",
                "train_windows",
                "val_windows",
                "test_windows",
            ],
        ),
        "",
        "### P4 Joint-disjoint",
        "",
        "P4 is a read-only reconstruction from the canonical fold manifests. "
        "Its indices and index hashes were compared with the canonical inference rule. "
        "No canonical split file, split index, model implementation, or canonical result "
        "was modified.",
        "",
        "## Dataset counts and leakage audit",
        "",
        _markdown_table(
            audit,
            [
                "protocol",
                "split_id",
                "train_windows",
                "val_windows",
                "test_windows",
                "train_recordings",
                "val_recordings",
                "test_recordings",
            ],
        ),
        "",
        _markdown_table(
            audit,
            [
                "protocol",
                "split_id",
                "bearing_overlap",
                "condition_overlap",
                "recording_overlap",
                "source_window_overlap",
                "class_distribution_status",
                "status",
            ],
        ),
        "",
        "`bearing_overlap` and `condition_overlap` are reported as `allowed` where that "
        "is part of the protocol definition. The CSV also records each train/test and "
        "validation/test intersection explicitly.",
        "",
        "### P4 canonical audit",
        "",
        f"- Split audits passed: **{p4['status'].eq('PASS').all()}**.",
        f"- Canonical P4 result rows available for reuse: **{len(p4_run_index)}** "
        f"({len(context.models)} models x {len(context.folds)} folds x "
        f"{len(context.model_seeds)} seeds).",
        "- Saved predictions reproduced accuracy and Macro-F1 for every reused row.",
        "- P4 bearing/test-condition/recording overlap: "
        f"{p4['bearing_overlap'].iloc[0]}/{p4['condition_overlap'].iloc[0]}/"
        f"{int(p4['recording_overlap'].sum())}.",
        "",
        "## Bearing eligibility",
        "",
        _markdown_table(
            eligibility,
            [
                "bearing_id",
                "fault_class",
                "damage_origin",
                "available_conditions",
                "recording_count",
                "missing_recording_count",
                "is_canonical_heldout",
            ],
        ),
        "",
        "## Run budget",
        "",
        f"- Models: {', '.join(MODEL_LABELS[method] for method in context.models)}.",
        f"- Canonical model seeds: {', '.join(map(str, context.model_seeds))}.",
        f"- Expected registered evaluations: "
        f"**{run_contract['registered_evaluations_total']}**.",
        f"- New training evaluations for P1-P3: "
        f"**{run_contract['new_training_runs']}**.",
        f"- Existing P4 evaluations reused: **{run_contract['reused_p4_runs']}**.",
        f"- Smoke stage: {run_contract['smoke_unique_new_runs']} unique run.",
        f"- Pilot stage: {run_contract['pilot_unique_new_runs']} unique runs, with the "
        "smoke run reusable as the P1 pilot row.",
        f"- Remaining full-stage runs after smoke and pilot: "
        f"**{run_contract['full_new_runs_after_smoke_and_pilot']}**.",
        "",
        "Estimated additional training time for the complete P1-P3 matrix: "
        f"**{runtime['estimated_new_training_minutes_low']:.1f}-"
        f"{runtime['estimated_new_training_minutes_high']:.1f} minutes** on the local "
        "RTX 5080, based on canonical runtime scaling. The estimate excludes duplicated "
        "smoke/pilot work already included in the full matrix, data loading, and figure "
        "generation. A smoke measurement will replace this estimate before full execution.",
        "",
        "## Training budget contract",
        "",
        f"All protocols use the canonical training block: `{json.dumps(context.training, sort_keys=True)}`. "
        "The only permitted change between protocols is the frozen split assignment. "
        "Per-window standardization and deterministic CWT preprocessing are already "
        "embedded in the canonical cache; no statistic is fitted on validation or test.",
        "",
        "## Gate decision",
        "",
        f"- Overall Phase A-C status: **{'PASS' if all_pass else 'FAIL'}**.",
        "- Training started in this stage: **No**.",
        f"- Blocker detected: **{'No' if all_pass else 'Yes'}**.",
        "- Next action: obtain human approval of these split definitions before running "
        "the one-run smoke test and three-run pilot.",
        "",
    ]
    return "\n".join(lines)


def _load_existing_results(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=PROTOCOL_RESULT_COLUMNS)
    return pd.read_csv(path)


def prepare_protocol_ladder(
    root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    context = load_ladder_context(
        root=Path.cwd() if root is None else root,
        config_path=config_path,
    )
    plots_dir = context.output_dir / "figures"
    runs_dir = context.output_dir / "runs"
    plots_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    try:
        plans = build_protocol_plans(context)
    except Exception as exc:
        blocker = _blocker_report(context, f"{type(exc).__name__}: {exc}")
        raise RuntimeError(f"Protocol ladder blocked; see {blocker}") from exc

    audit = split_audit_frame(context, plans)
    failed = audit.loc[audit["status"].ne("PASS")]
    if not failed.empty:
        audit_path = write_csv(context.output_dir / "split_audit.csv", audit)
        blocker = _blocker_report(
            context,
            "One or more protocol splits failed independent leakage audit.",
            audit,
        )
        raise ValueError(
            f"Protocol ladder blocked by split audit {audit_path}; see {blocker}"
        )
    blocker_path = context.output_dir / "PROTOCOL_LADDER_BLOCKER_REPORT.md"
    if blocker_path.is_file():
        blocker_path.unlink()

    schema = metadata_schema_frame(context)
    eligibility = build_bearing_eligibility(context)
    write_csv(context.output_dir / "metadata_schema.csv", schema)
    write_csv(context.output_dir / "bearing_eligibility.csv", eligibility)
    write_json(
        context.output_dir / "protocol_definitions.json",
        [
            {
                "protocol": definition.protocol,
                "protocol_label": definition.label,
                "recording_isolated": definition.recording_isolated,
                "bearing_isolated": definition.bearing_isolated,
                "condition_isolated": definition.condition_isolated,
            }
            for definition in PROTOCOL_DEFINITIONS
        ],
    )

    manifest_rows: list[dict[str, Any]] = []
    for plan in plans:
        _, index_row = write_split_manifest(context, plan)
        manifest_rows.append(index_row)
    manifest_index = pd.DataFrame(manifest_rows)
    write_csv(context.output_dir / "manifests" / "manifest_index.csv", manifest_index)
    split_audit_path = write_csv(context.output_dir / "split_audit.csv", audit)

    p4_frame, p4_run_index = canonical_p4_reuse(context, plans)
    write_csv(
        context.output_dir / "manifests" / "p4" / "canonical_reuse_index.csv",
        p4_run_index,
    )
    results_path = context.output_dir / "protocol_ladder_results.csv"
    existing = _load_existing_results(results_path)
    non_p4 = existing.loc[existing["protocol"].astype(str).ne("P4")].copy()
    if not non_p4.empty:
        new_hashes = {plan.split_id: plan.split_hash for plan in plans}
        for row in non_p4.itertuples(index=False):
            expected = new_hashes.get(str(row.split_id))
            if expected is None or expected != str(row.split_hash):
                blocker = _blocker_report(
                    context,
                    "Existing P1-P3 results refer to a split that would be regenerated. "
                    "Refusing to overwrite completed ladder evidence.",
                )
                raise ValueError(f"Prepared split conflict; see {blocker}")
    results = (
        p4_frame.copy()
        if non_p4.empty
        else pd.concat([non_p4, p4_frame], ignore_index=True)
    )
    results = results.loc[:, PROTOCOL_RESULT_COLUMNS]
    write_csv(results_path, results)
    if not (context.output_dir / "protocol_summary.csv").exists():
        write_csv(
            context.output_dir / "protocol_summary.csv",
            pd.DataFrame(
                columns=[
                    "protocol",
                    "protocol_label",
                    "model",
                    "model_label",
                    "macro_f1_mean",
                    "macro_f1_sd",
                    "accuracy_mean",
                    "accuracy_sd",
                    "balanced_accuracy_mean",
                    "balanced_accuracy_sd",
                    "evaluations",
                ]
            ),
        )
    if not (context.output_dir / "paired_comparisons.csv").exists():
        write_csv(
            context.output_dir / "paired_comparisons.csv",
            pd.DataFrame(
                columns=[
                    "protocol_a",
                    "protocol_b",
                    "model",
                    "delta_macro_f1",
                    "delta_accuracy",
                    "comparison_type",
                ]
            ),
        )

    runtime = _historical_runtime_estimate(context, plans)
    run_contract = expected_run_contract(context, plans)
    report = _build_stage_report(
        context,
        audit=audit,
        manifests=manifest_index,
        eligibility=eligibility,
        runtime=runtime,
        run_contract=run_contract,
        p4_run_index=p4_run_index,
    )
    report_path = context.output_dir / "PROTOCOL_LADDER_SPLIT_REPORT.md"
    report_path.write_text(report + "\n", encoding="utf-8")
    prepare_summary = {
        "status": "PASS",
        "stage": "metadata_manifest_audit",
        "git_commit": _git_commit(context.root),
        "config_path": context.config_path.relative_to(context.root).as_posix(),
        "config_sha256": sha256_file(context.config_path),
        "canonical_config_path": context.canonical_config_path.relative_to(
            context.root
        ).as_posix(),
        "canonical_config_sha256": sha256_file(context.canonical_config_path),
        "canonical_results_sha256": sha256_file(context.canonical_results_path),
        "dataset_cache_sha256": sha256_file(context.cache_path),
        "raw_source_cache_sha256": sha256_file(context.raw_cache_path),
        "split_audit_sha256": split_audit_path,
        "manifest_count": len(manifest_index),
        "bearing_count": int(context.samples["bearing_id"].nunique()),
        "condition_count": int(context.samples["operating_condition"].nunique()),
        "class_count": len(context.class_names),
        "window_count": len(context.samples),
        "recording_count": int(context.samples["recording_id"].nunique()),
        "heldout_bearings": list(context.heldout_bearings),
        "run_contract": run_contract,
        "runtime_estimate": runtime,
        "report_path": report_path.relative_to(context.root).as_posix(),
        "training_started": False,
    }
    write_json(context.output_dir / "prepare_summary.json", prepare_summary)
    return prepare_summary
