"""Summaries, descriptive protocol effects, publication figures, and report."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from ..visualization.style import (
    INK_COLOR,
    MUTED_COLOR,
    apply_paper_style,
    method_color,
)
from .constants import (
    FOCUS_PROTOCOL_COMPARISONS,
    MODEL_LABELS,
    PAIRWISE_PROTOCOL_COMPARISONS,
    PROTOCOL_BY_ID,
    PROTOCOL_DEFINITIONS,
)
from .io import read_json, write_csv, write_json
from .metadata import LadderContext, load_ladder_context


SUMMARY_COLUMNS = [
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
    "domain_units",
    "domain_unit_type",
]

COMPARISON_COLUMNS = [
    "protocol_a",
    "protocol_b",
    "model",
    "model_label",
    "metric",
    "delta",
    "ci_low",
    "ci_high",
    "comparison_type",
    "source_domain_units",
    "target_domain_units",
    "interpretation",
]


def _numeric_results(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result = result.loc[result["status"].astype(str).str.lower().eq("success")].copy()
    for column in (
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "model_seed",
    ):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.loc[
        result[["macro_f1", "accuracy", "balanced_accuracy"]].notna().all(axis=1)
    ]


def summarize_protocols(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (protocol, model), group in results.groupby(["protocol", "model"], sort=True):
        if protocol == "P1":
            units = group["split_id"].nunique()
            unit_type = "recording-level random split replicates"
        elif protocol == "P2":
            units = group["split_id"].nunique()
            unit_type = "fixed canonical bearing holdout"
        else:
            units = group["condition_fold"].nunique()
            unit_type = "operating-condition folds"
        rows.append(
            {
                "protocol": protocol,
                "protocol_label": PROTOCOL_BY_ID[protocol].label,
                "model": model,
                "model_label": MODEL_LABELS.get(model, model),
                "macro_f1_mean": float(group["macro_f1"].mean()),
                "macro_f1_sd": float(group["macro_f1"].std(ddof=1)),
                "accuracy_mean": float(group["accuracy"].mean()),
                "accuracy_sd": float(group["accuracy"].std(ddof=1)),
                "balanced_accuracy_mean": float(group["balanced_accuracy"].mean()),
                "balanced_accuracy_sd": float(
                    group["balanced_accuracy"].std(ddof=1)
                ),
                "evaluations": int(len(group)),
                "domain_units": int(units),
                "domain_unit_type": unit_type,
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _domain_summaries(
    results: pd.DataFrame,
    protocol: str,
) -> pd.DataFrame:
    selected = results.loc[results["protocol"].eq(protocol)]
    if protocol == "P1":
        unit_columns = ["model", "split_id"]
    else:
        unit_columns = ["model", "condition_fold"]
    return (
        selected.groupby(unit_columns, dropna=False)[
            ["macro_f1", "accuracy", "balanced_accuracy"]
        ]
        .mean()
        .reset_index()
    )


def _bootstrap_mean_interval(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    alpha = 1.0 - confidence_level
    return float(np.quantile(draws, alpha / 2)), float(
        np.quantile(draws, 1 - alpha / 2)
    )


def _bootstrap_difference_interval(
    source: np.ndarray,
    target: np.ndarray,
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> tuple[float, float]:
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(source) < 2 or len(target) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    source_draws = rng.choice(
        source,
        size=(samples, len(source)),
        replace=True,
    ).mean(axis=1)
    target_draws = rng.choice(
        target,
        size=(samples, len(target)),
        replace=True,
    ).mean(axis=1)
    differences = target_draws - source_draws
    alpha = 1.0 - confidence_level
    return float(np.quantile(differences, alpha / 2)), float(
        np.quantile(differences, 1 - alpha / 2)
    )


def _comparison_for_metrics(
    results: pd.DataFrame,
    *,
    protocol_a: str,
    protocol_b: str,
    model: str,
    metrics: list[str],
    bootstrap: dict[str, Any],
) -> list[dict[str, Any]]:
    source = _domain_summaries(results, protocol_a)
    target = _domain_summaries(results, protocol_b)
    source = source.loc[source["model"].eq(model)]
    target = target.loc[target["model"].eq(model)]
    if source.empty or target.empty:
        return []

    fold_aligned = protocol_a == "P3" and protocol_b == "P4"
    if fold_aligned:
        pivot_a = (
            results.loc[
                results["protocol"].eq(protocol_a) & results["model"].eq(model)
            ]
            .groupby(["condition_fold", "model_seed"])["macro_f1"]
            .mean()
        )
        pivot_b = (
            results.loc[
                results["protocol"].eq(protocol_b) & results["model"].eq(model)
            ]
            .groupby(["condition_fold", "model_seed"])["macro_f1"]
            .mean()
        )
        aligned = pd.concat([pivot_a, pivot_b], axis=1, keys=["a", "b"]).dropna()
        fold_delta = aligned.groupby(level=0).apply(
            lambda group: float((group["b"] - group["a"]).mean()),
            include_groups=False,
        )
        comparison_type = "fold-aligned descriptive"
        source_units = int(aligned.index.get_level_values(0).nunique())
        target_units = source_units
    else:
        fold_delta = pd.Series(dtype=float)
        comparison_type = "descriptive, non-paired domain summaries"
        source_units = int(source["split_id"].nunique()) if "split_id" in source else len(source)
        target_units = int(target["split_id"].nunique()) if "split_id" in target else len(target)
        if protocol_a == "P1":
            source_units = int(source["split_id"].nunique())
        if protocol_b == "P1":
            target_units = int(target["split_id"].nunique())
        if protocol_a == "P2":
            source_units = 1
        if protocol_b == "P2":
            target_units = 1

    rows: list[dict[str, Any]] = []
    for metric in metrics:
        if fold_aligned and metric == "macro_f1":
            values = fold_delta.to_numpy(dtype=float)
            point = float(np.mean(values)) if len(values) else float("nan")
            low, high = _bootstrap_mean_interval(
                values,
                samples=int(bootstrap["samples"]),
                seed=int(bootstrap["seed"]),
                confidence_level=float(bootstrap["confidence_level"]),
            )
        elif fold_aligned:
            values_a = (
                results.loc[
                    results["protocol"].eq(protocol_a)
                    & results["model"].eq(model)
                ]
                .groupby(["condition_fold", "model_seed"])[metric]
                .mean()
            )
            values_b = (
                results.loc[
                    results["protocol"].eq(protocol_b)
                    & results["model"].eq(model)
                ]
                .groupby(["condition_fold", "model_seed"])[metric]
                .mean()
            )
            aligned = pd.concat(
                [values_a, values_b],
                axis=1,
                keys=["a", "b"],
            ).dropna()
            fold_metric_delta = aligned.groupby(level=0).apply(
                lambda group: float((group["b"] - group["a"]).mean()),
                include_groups=False,
            )
            values = fold_metric_delta.to_numpy(dtype=float)
            point = float(np.mean(values)) if len(values) else float("nan")
            low, high = _bootstrap_mean_interval(
                values,
                samples=int(bootstrap["samples"]),
                seed=int(bootstrap["seed"]) + metrics.index(metric),
                confidence_level=float(bootstrap["confidence_level"]),
            )
        else:
            point = float(target[metric].mean() - source[metric].mean())
            low, high = _bootstrap_difference_interval(
                source[metric].to_numpy(dtype=float),
                target[metric].to_numpy(dtype=float),
                samples=int(bootstrap["samples"]),
                seed=int(bootstrap["seed"]) + metrics.index(metric),
                confidence_level=float(bootstrap["confidence_level"]),
            )
        rows.append(
            {
                "protocol_a": protocol_a,
                "protocol_b": protocol_b,
                "model": model,
                "model_label": MODEL_LABELS.get(model, model),
                "metric": metric,
                "delta": point,
                "ci_low": low,
                "ci_high": high,
                "comparison_type": comparison_type,
                "source_domain_units": source_units,
                "target_domain_units": target_units,
                "interpretation": (
                    "score_B - score_A; this is a protocol-associated performance "
                    "difference, not a causal leak estimate"
                ),
            }
        )
    return rows


def compute_protocol_effects(
    results: pd.DataFrame,
    context: LadderContext,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bootstrap = dict(context.config["bootstrap"])
    for protocol_a, protocol_b in PAIRWISE_PROTOCOL_COMPARISONS:
        for model in context.models:
            rows.extend(
                _comparison_for_metrics(
                    results,
                    protocol_a=protocol_a,
                    protocol_b=protocol_b,
                    model=model,
                    metrics=["macro_f1", "accuracy"],
                    bootstrap=bootstrap,
                )
            )
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def _save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def render_figures(
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    output_dir: Path,
    *,
    partial: bool = False,
) -> list[Path]:
    apply_paper_style()
    prefix = "smoke_" if partial else ""
    protocols = [
        definition.protocol
        for definition in PROTOCOL_DEFINITIONS
        if summary["protocol"].eq(definition.protocol).any()
    ]
    markers = {"raw_cnn": "o", "cwt_cnn": "s", "cwt_gru": "^"}
    linestyles = {"raw_cnn": "-", "cwt_cnn": "--", "cwt_gru": "-."}
    x = np.arange(len(protocols))

    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    for model in [value for value in MODEL_LABELS if summary["model"].eq(value).any()]:
        group = (
            summary.loc[summary["model"].eq(model)]
            .set_index("protocol")
            .reindex(protocols)
        )
        ax.errorbar(
            x,
            group["macro_f1_mean"].to_numpy(dtype=float),
            yerr=group["macro_f1_sd"].fillna(0).to_numpy(dtype=float),
            color=method_color(model),
            markeredgecolor=INK_COLOR,
            markeredgewidth=0.7,
            marker=markers[model],
            linestyle=linestyles[model],
            capsize=3,
            label=MODEL_LABELS[model],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            PROTOCOL_BY_ID[protocol].label.replace(" ", "\n", 1)
            for protocol in protocols
        ]
    )
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.7)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.text(
        0.0,
        -0.28,
        "Points: mean; error bars: SD across evaluation rows. "
        "Model seeds are repeated computational realizations.",
        transform=ax.transAxes,
        fontsize=7,
        color=MUTED_COLOR,
    )
    _save_figure(
        fig,
        output_dir,
        f"{prefix}fig_protocol_ladder_macro_f1",
    )

    fig, ax = plt.subplots(figsize=(6.2, 2.65))
    ax.axis("off")
    table_data = []
    for definition in PROTOCOL_DEFINITIONS:
        table_data.append(
            [
                definition.protocol,
                definition.label,
                "✓" if definition.recording_isolated else "–",
                "✓" if definition.bearing_isolated else "–",
                "✓" if definition.condition_isolated else "–",
            ]
        )
    table = ax.table(
        cellText=table_data,
        colLabels=[
            "Protocol",
            "Evaluation regime",
            "Recording isolated",
            "Bearing isolated",
            "Condition isolated",
        ],
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.45)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(INK_COLOR)
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor(method_color("raw_cnn"))
            cell.set_text_props(weight="bold")
    _save_figure(fig, output_dir, f"{prefix}fig_protocol_matrix")

    selected = comparisons.loc[
        comparisons["metric"].eq("macro_f1")
        & comparisons.apply(
            lambda row: (row["protocol_a"], row["protocol_b"])
            in FOCUS_PROTOCOL_COMPARISONS,
            axis=1,
        )
    ].copy()
    labels = [
        f"{a} → {b}" for a, b in FOCUS_PROTOCOL_COMPARISONS
    ]
    models = [model for model in MODEL_LABELS if selected["model"].eq(model).any()]
    width = 0.24
    x = np.arange(len(labels))
    hatches = {"raw_cnn": "", "cwt_cnn": "//", "cwt_gru": ".."}
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for offset, model in zip([-width, 0.0, width], models, strict=False):
        lookup = (
            selected.loc[selected["model"].eq(model)]
            .set_index(["protocol_a", "protocol_b"])
        )
        values = []
        errors = []
        for pair in FOCUS_PROTOCOL_COMPARISONS:
            if pair not in lookup.index:
                values.append(np.nan)
                errors.append([0.0, 0.0])
                continue
            row = lookup.loc[pair]
            values.append(float(row["delta"]))
            low = float(row["ci_low"])
            high = float(row["ci_high"])
            if np.isfinite(low) and np.isfinite(high):
                errors.append(
                    [
                        max(0.0, float(row["delta"]) - low),
                        max(0.0, high - float(row["delta"])),
                    ]
                )
            else:
                errors.append([0.0, 0.0])
        ax.bar(
            x + offset,
            values,
            width,
            yerr=np.asarray(errors).T,
            color=method_color(model),
            edgecolor=INK_COLOR,
            linewidth=0.7,
            hatch=hatches[model],
            capsize=3,
            label=MODEL_LABELS[model],
        )
    ax.axhline(0, color=INK_COLOR, linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Δ Macro-F1 (B − A)")
    ax.grid(axis="y", alpha=0.7)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    _save_figure(
        fig,
        output_dir,
        f"{prefix}fig_protocol_delta_macro_f1",
    )
    return sorted(output_dir.glob(f"{prefix}fig_protocol_*"))


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    selected = frame.loc[:, columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in selected.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(str(value).replace("|", "\\|") for value in row)
            + " |"
        )
    return "\n".join(lines)


def _full_report(
    context: LadderContext,
    results: pd.DataFrame,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    audit: pd.DataFrame,
) -> str:
    display_summary = summary.copy()
    for metric in ("macro_f1", "accuracy", "balanced_accuracy"):
        display_summary[f"{metric} mean ± SD"] = display_summary.apply(
            lambda row: f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_sd']:.3f}",
            axis=1,
        )
    display_comparisons = comparisons.loc[
        comparisons["metric"].isin(["macro_f1", "accuracy"])
    ].copy()
    display_comparisons["Δ (B − A)"] = display_comparisons["delta"].map(
        lambda value: f"{value:+.3f}" if np.isfinite(value) else "NA"
    )
    display_comparisons["interval"] = display_comparisons.apply(
        lambda row: (
            f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"
            if np.isfinite(row["ci_low"]) and np.isfinite(row["ci_high"])
            else "NA (one domain unit)"
        ),
        axis=1,
    )
    p1_p4 = comparisons.loc[
        comparisons["protocol_a"].eq("P1")
        & comparisons["protocol_b"].eq("P4")
        & comparisons["metric"].eq("macro_f1")
    ].set_index("model")
    p2_p4 = comparisons.loc[
        comparisons["protocol_a"].eq("P2")
        & comparisons["protocol_b"].eq("P4")
        & comparisons["metric"].eq("macro_f1")
    ].set_index("model")
    findings = [
        (
            f"P1 → P4 Macro-F1 differences ranged from "
            f"{p1_p4['delta'].min():+.3f} to {p1_p4['delta'].max():+.3f}."
        ),
        (
            f"P2 → P4 Macro-F1 differences ranged from "
            f"{p2_p4['delta'].min():+.3f} to {p2_p4['delta'].max():+.3f}. "
            "The direction and magnitude are reported as observed; monotonic "
            "degradation was not imposed."
        ),
    ]
    if (p1_p4["delta"] >= 0).any():
        findings.append(
            "At least one model did not have lower Macro-F1 under P4 than P1. "
            "This result is retained without reinterpretation."
        )
    if (p2_p4["delta"] < 0).any():
        findings.append(
            "For at least one model, P2 had higher Macro-F1 than P4; the stricter "
            "protocol was not uniformly associated with lower performance."
        )
    return "\n".join(
        [
            "# Leakage-Safe Evaluation Protocol Ladder",
            "",
            "**Status: complete.** This report was generated from the independent "
            "protocol-ladder result registry.",
            "",
            "## Research Question",
            "",
            "How does reported diagnostic performance change as recording, physical-bearing, "
            "and operating-condition isolation are progressively enforced on the Paderborn "
            "benchmark?",
            "",
            "## Protocol Definitions",
            "",
            "| Protocol | Label | Recording isolated | Bearing isolated | Condition isolated |",
            "| --- | --- | ---: | ---: | ---: |",
            *[
                f"| {definition.protocol} | {definition.label} | "
                f"{'yes' if definition.recording_isolated else 'no'} | "
                f"{'yes' if definition.bearing_isolated else 'no'} | "
                f"{'yes' if definition.condition_isolated else 'no'} |"
                for definition in PROTOCOL_DEFINITIONS
            ],
            "",
            "P1 is recording-safe IID-like evaluation. It is not a deliberately leaked "
            "window protocol.",
            "",
            "## Split Construction",
            "",
            "- P1: four independently generated, class-stratified recording-level splits "
            "with 70/15/15 target fractions.",
            "- P2: canonical held-out bearing identities form test; one remaining bearing "
            "per class forms validation; all operating conditions may overlap.",
            "- P3: one canonical condition is test, one development condition is validation, "
            "and the other two conditions are train.",
            "- P4: read-only reuse of the canonical joint-disjoint condition folds.",
            "",
            "Every split is frozen as an auditable sample CSV plus JSON summary under "
            "`results/protocol_ladder/manifests/`.",
            "",
            "## Leakage Audit",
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
            "## Dataset Counts",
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
            "## Training Budget",
            "",
            f"All protocols use `{context.canonical_config_path.relative_to(context.root).as_posix()}`: "
            f"`{context.training}`. Optimizer, learning rate, batch size, epoch budget, "
            "early stopping, deterministic preprocessing, window length, augmentation, "
            "and model seeds are identical. Only the frozen split differs. "
            "No scaler statistic is fitted on validation or test.",
            "",
            f"Canonical model seeds: {', '.join(map(str, context.model_seeds))}.",
            "",
            "## Models",
            "",
            "- Raw 1D-CNN: waveform baseline.",
            "- CWT 2D-CNN: time-frequency representation baseline.",
            "- CWT-GRU: full fusion model.",
            "",
            "## Results",
            "",
            _markdown_table(
                display_summary,
                [
                    "protocol",
                    "model_label",
                    "macro_f1 mean ± SD",
                    "accuracy mean ± SD",
                    "balanced_accuracy mean ± SD",
                    "evaluations",
                ],
            ),
            "",
            "## Protocol-associated Differences",
            "",
            "The reported quantity is Δ(B → A) = score_B − score_A. Negative values "
            "indicate lower performance under protocol B.",
            "",
            _markdown_table(
                display_comparisons,
                [
                    "protocol_a",
                    "protocol_b",
                    "model_label",
                    "metric",
                    "Δ (B − A)",
                    "interval",
                    "comparison_type",
                ],
            ),
            "",
            "## Statistical Treatment",
            "",
            "P1 split replicates are recording-level random partitions. P3 and P4 units "
            "are operating-condition folds, and P2 has one fixed physical-bearing holdout. "
            "These units are not interchangeable. P1-P4, P2-P4, and P1-P3 comparisons are "
            "descriptive differences with bootstrap intervals over split/fold summaries. "
            "P3 versus P4 is fold-aligned by condition and model seed. No P1 split is "
            "treated as naturally paired with a P4 fold.",
            "",
            "Model seeds are repeated computational realizations and are not treated as "
            "independent physical domains. The protocol summary reports all evaluation "
            "rows, but inference does not use their count as an independent sample size. "
            "No t-test or sign-flip test is applied across protocol types with different "
            "physical units.",
            "",
            "## Unexpected Findings",
            "",
            *[f"- {finding}" for finding in findings],
            "",
            "## Interpretation Boundaries",
            "",
            "The protocol ladder quantifies performance differences associated with "
            "progressively different isolation constraints on this Paderborn benchmark. "
            "It does not by itself establish that every conventional bearing-diagnosis "
            "study is affected by the same magnitude of optimism.",
            "",
            "No manuscript Abstract, Conclusion, README key finding, canonical manifest, "
            "canonical model, or canonical result was modified by this module.",
            "",
        ]
    )


def _write_smoke_report(
    context: LadderContext,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    figure_paths: list[Path],
) -> Path:
    results = pd.read_csv(context.output_dir / "protocol_ladder_results.csv")
    smoke_rows = results.loc[
        results["protocol"].astype(str).eq("P1")
        & results["split_id"].astype(str).eq("p1_split_1")
        & results["model"].astype(str).eq("raw_cnn")
        & pd.to_numeric(results["model_seed"], errors="coerce").eq(42)
        & results["status"].astype(str).eq("success")
    ]
    if len(smoke_rows) != 1:
        raise ValueError("Smoke report requires exactly one P1 Raw CNN seed-42 row")
    smoke = smoke_rows.iloc[0]
    metrics_path = (context.root / str(smoke["config_path"])).parent / "metrics.json"
    diagnostics = read_json(metrics_path)["training_diagnostics"]
    path = context.output_dir / "SMOKE_TEST_REPORT.md"
    lines = [
        "# Protocol Ladder Smoke Test",
        "",
        (
            "**Status: PASS**"
            if diagnostics["checkpoint_replay_deterministic"]
            and diagnostics["metrics_reproduced"]
            and diagnostics["logits_finite"]
            else "**Status: BLOCKED**"
        ),
        "",
        "One Raw 1D-CNN run was trained and evaluated through the frozen P1 split. "
        "Dataloader, training, evaluation, checkpoint, CSV registry, statistics, and "
        "figure generation completed without error.",
        "",
        "## Sanity and runtime",
        "",
        "| Check | Value |",
        "| --- | ---: |",
        f"| Runtime seconds | {float(smoke['runtime_seconds']):.3f} |",
        f"| Peak GPU memory MB | {float(diagnostics['peak_gpu_memory_mb']):.1f} |",
        f"| Selected epoch | {int(smoke['selected_epoch'])} |",
        f"| Validation Macro-F1 | {float(smoke['val_best_macro_f1']):.4f} |",
        f"| Test Macro-F1 | {float(smoke['macro_f1']):.4f} |",
        f"| Test accuracy | {float(smoke['accuracy']):.4f} |",
        f"| Balanced accuracy | {float(smoke['balanced_accuracy']):.4f} |",
        f"| Finite logits | {diagnostics['logits_finite']} |",
        f"| Checkpoint replay deterministic | {diagnostics['checkpoint_replay_deterministic']} |",
        f"| Metrics reproduced | {diagnostics['metrics_reproduced']} |",
        f"| Prediction class count | {int(diagnostics['prediction_class_count'])} |",
        f"| Warnings | {', '.join(diagnostics['warnings']) or 'none'} |",
        "",
        "Generated diagnostic figure files:",
        *[f"- `{figure.relative_to(context.root).as_posix()}`" for figure in figure_paths],
        "",
        "Summary rows available:",
        "",
        _markdown_table(
            summary,
            [
                "protocol",
                "model_label",
                "macro_f1_mean",
                "accuracy_mean",
                "balanced_accuracy_mean",
                "evaluations",
            ],
        ),
        "",
        "These smoke artifacts are diagnostic only and are not manuscript results.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _validate_full_matrix(
    context: LadderContext,
    results: pd.DataFrame,
) -> None:
    if not results["status"].astype(str).str.lower().eq("success").all():
        raise ValueError("Protocol ladder registry contains unsuccessful rows")
    expected = {
        "P1": 4 * len(context.models) * len(context.model_seeds),
        "P2": 1 * len(context.models) * len(context.model_seeds),
        "P3": 4 * len(context.models) * len(context.model_seeds),
        "P4": 4 * len(context.models) * len(context.model_seeds),
    }
    counts = results["protocol"].value_counts().to_dict()
    if counts != expected:
        raise ValueError(f"Full protocol matrix row counts differ: {counts} != {expected}")
    for protocol, group in results.groupby("protocol"):
        duplicated = group.duplicated(["model", "model_seed", "split_id"]).any()
        if duplicated:
            raise ValueError(f"Duplicate evaluation keys under {protocol}")


def analyze_protocol_ladder(
    context: LadderContext,
    *,
    partial: bool = False,
) -> dict[str, Any]:
    results_path = context.output_dir / "protocol_ladder_results.csv"
    if not results_path.is_file():
        raise FileNotFoundError(results_path)
    results = pd.read_csv(results_path)
    numeric = _numeric_results(results)
    if numeric.empty:
        raise ValueError("No successful protocol-ladder observations to analyze")
    if not partial:
        _validate_full_matrix(context, results)
    summary = summarize_protocols(numeric)
    comparisons = compute_protocol_effects(numeric, context)
    write_csv(context.output_dir / "protocol_summary.csv", summary)
    write_csv(context.output_dir / "paired_comparisons.csv", comparisons)
    figure_dir = context.output_dir / "figures"
    if partial:
        figure_dir = figure_dir / "smoke"
    figure_paths = render_figures(
        summary,
        comparisons,
        figure_dir,
        partial=partial,
    )
    analysis_summary: dict[str, Any] = {
        "partial": partial,
        "successful_results": len(numeric),
        "protocol_evaluation_counts": {
            key: int(value)
            for key, value in numeric["protocol"].value_counts().sort_index().items()
        },
        "figure_paths": [
            path.relative_to(context.root).as_posix() for path in figure_paths
        ],
        "summary_path": (
            context.output_dir / "protocol_summary.csv"
        ).relative_to(context.root).as_posix(),
        "comparison_path": (
            context.output_dir / "paired_comparisons.csv"
        ).relative_to(context.root).as_posix(),
    }
    if partial:
        report_path = _write_smoke_report(
            context,
            summary,
            comparisons,
            figure_paths,
        )
        analysis_summary["report_path"] = report_path.relative_to(context.root).as_posix()
    else:
        audit = pd.read_csv(context.output_dir / "split_audit.csv")
        report = _full_report(context, results, summary, comparisons, audit)
        report_path = context.output_dir / "PROTOCOL_LADDER_REPORT.md"
        report_path.write_text(report + "\n", encoding="utf-8")
        analysis_summary["report_path"] = report_path.relative_to(
            context.root
        ).as_posix()
    write_json(context.output_dir / "analysis_summary.json", analysis_summary)
    return analysis_summary
