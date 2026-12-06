"""Descriptive analysis, figures, and report for the Raw-CNN matched pilot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..visualization.style import (
    INK_COLOR,
    PAPER_COLORS,
    apply_paper_style,
)
from .constants import PROTOCOL_BY_ID
from .io import write_csv, write_json
from .matched_design import MATCHED_RESULT_ROOT
from .metadata import LadderContext


PROTOCOL_COLORS = {
    "P1": PAPER_COLORS[0],
    "P2": PAPER_COLORS[1],
    "P3": PAPER_COLORS[3],
    "P4": PAPER_COLORS[9],
}

FOLD_COLORS = (
    PAPER_COLORS[0],
    PAPER_COLORS[3],
    PAPER_COLORS[6],
    PAPER_COLORS[9],
)

CONTRASTS = {
    "P2-P1": lambda values: values["P2"] - values["P1"],
    "P4-P3": lambda values: values["P4"] - values["P3"],
    "P3-P1": lambda values: values["P3"] - values["P1"],
    "P4-P2": lambda values: values["P4"] - values["P2"],
    "P4-P1": lambda values: values["P4"] - values["P1"],
    "interaction": lambda values: (
        values["P4"] - values["P3"] - values["P2"] + values["P1"]
    ),
}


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


def _save(fig: plt.Figure, root: Path, stem: str) -> list[Path]:
    png = root / f"{stem}.png"
    pdf = root / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def _render_2x2(results: pd.DataFrame, output_dir: Path) -> list[Path]:
    pivot = results.pivot(
        index="fold",
        columns="protocol",
        values="macro_f1",
    )
    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), sharey=True)
    layout = {
        "P1": (0, 0),
        "P3": (0, 1),
        "P2": (1, 0),
        "P4": (1, 1),
    }
    for protocol, (row, column) in layout.items():
        ax = axes[row, column]
        values = pivot[protocol].to_numpy(dtype=float)
        mean = float(values.mean())
        sd = float(values.std(ddof=1))
        fold_positions = np.arange(1, len(values) + 1)
        ax.scatter(
            fold_positions,
            values,
            s=28,
            color=PROTOCOL_COLORS[protocol],
            edgecolor=INK_COLOR,
            linewidth=0.6,
            zorder=3,
        )
        ax.axhline(
            mean,
            color=INK_COLOR,
            linestyle="--",
            linewidth=1.0,
            label="mean",
        )
        ax.fill_between(
            [0.5, len(values) + 0.5],
            mean - sd,
            mean + sd,
            color=PROTOCOL_COLORS[protocol],
            alpha=0.15,
            linewidth=0,
        )
        ax.set_xlim(0.5, len(values) + 0.5)
        ax.set_xticks(fold_positions)
        ax.set_xticklabels([f"F{fold}" for fold in pivot.index])
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y", alpha=0.7)
        ax.set_title(protocol, fontweight="bold")
        ax.text(
            0.04,
            0.94,
            f"mean {mean:.3f}\nSD {sd:.3f}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
    axes[0, 0].set_ylabel("Bearing seen\nMacro-F1")
    axes[1, 0].set_ylabel("Bearing unseen\nMacro-F1")
    axes[0, 0].text(
        -0.30,
        1.02,
        "Condition seen",
        transform=axes[0, 0].transAxes,
        ha="left",
    )
    axes[0, 1].text(
        1.02,
        1.02,
        "Condition unseen",
        transform=axes[0, 1].transAxes,
    )
    fig.suptitle(
        "Matched-test 2 × 2 protocol design\n(Raw 1D-CNN, seed 42)",
        y=1.02,
    )
    return _save(fig, output_dir, "fig_raw_pilot_2x2")


def _render_fold_pairs(results: pd.DataFrame, output_dir: Path) -> list[Path]:
    pivot = results.pivot(
        index="fold",
        columns="protocol",
        values="macro_f1",
    )
    pairs = (("P1", "P2"), ("P1", "P3"), ("P2", "P4"), ("P3", "P4"))
    markers = ("o", "s", "^", "D")
    linestyles = ("-", "--", "-.", ":")
    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=True)
    for ax, (left, right) in zip(axes.flat, pairs, strict=True):
        for fold_id, fold in enumerate(pivot.index):
            values = [pivot.loc[fold, left], pivot.loc[fold, right]]
            ax.plot(
                [0, 1],
                values,
                marker=markers[fold_id],
                linestyle=linestyles[fold_id],
                color=FOLD_COLORS[fold_id],
                markeredgecolor=INK_COLOR,
                markeredgewidth=0.6,
                linewidth=1.2,
                label=f"fold {fold}",
            )
        ax.set_xticks([0, 1])
        ax.set_xticklabels([left, right])
        ax.set_title(f"{left} vs {right}")
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y", alpha=0.7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Matched-test Macro-F1")
    axes[0, 0].legend(ncol=2, loc="best")
    fig.suptitle("Fold-aligned matched-test comparisons (Raw 1D-CNN, seed 42)")
    return _save(fig, output_dir, "fig_raw_pilot_fold_pairs")


def _contrast_frame(results: pd.DataFrame) -> pd.DataFrame:
    pivot = results.pivot(
        index="fold",
        columns="protocol",
        values="macro_f1",
    )
    rows = []
    for fold, values in pivot.iterrows():
        row: dict[str, Any] = {"fold": fold}
        for name, function in CONTRASTS.items():
            row[name] = float(function(values))
        rows.append(row)
    frame = pd.DataFrame(rows)
    mean = {
        "fold": "mean",
        **{name: float(frame[name].mean()) for name in CONTRASTS},
    }
    sd = {
        "fold": "SD",
        **{name: float(frame[name].std(ddof=1)) for name in CONTRASTS},
    }
    return pd.concat([frame, pd.DataFrame([mean, sd])], ignore_index=True)


def _smoke_metrics(context: LadderContext) -> dict[str, Any]:
    natural = pd.read_csv(context.output_dir / "protocol_ladder_results.csv")
    rows = natural.loc[
        natural["protocol"].astype(str).eq("P1")
        & natural["split_id"].astype(str).eq("p1_split_1")
        & natural["model"].astype(str).eq("raw_cnn")
        & pd.to_numeric(natural["model_seed"], errors="coerce").eq(42)
        & natural["status"].astype(str).eq("success")
    ]
    if len(rows) != 1:
        raise ValueError("Smoke result row is missing or ambiguous")
    row = rows.iloc[0]
    config_path = context.root / str(row["config_path"])
    metrics_path = config_path.parent / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    diagnostics = metrics["training_diagnostics"]
    return {
        "runtime_seconds": float(row["runtime_seconds"]),
        "peak_gpu_memory_mb": float(diagnostics["peak_gpu_memory_mb"]),
        "selected_epoch": int(row["selected_epoch"]),
        "best_val_macro_f1": float(row["val_best_macro_f1"]),
        "macro_f1": float(row["macro_f1"]),
        "accuracy": float(row["accuracy"]),
        "balanced_accuracy": float(row["balanced_accuracy"]),
        "warnings": diagnostics["warnings"],
        "checkpoint_replay_deterministic": bool(
            diagnostics["checkpoint_replay_deterministic"]
        ),
        "metrics_reproduced": bool(diagnostics["metrics_reproduced"]),
        "logits_finite": bool(diagnostics["logits_finite"]),
    }


def analyze_matched_pilot(context: LadderContext) -> dict[str, Any]:
    output_dir = context.root / MATCHED_RESULT_ROOT
    results = pd.read_csv(output_dir / "matched_test_results.csv")
    audit = pd.read_csv(output_dir / "matched_test_audit.csv")
    results = results.loc[
        results["protocol"].isin(["P1", "P2", "P3", "P4"])
        & results["model"].astype(str).eq("raw_cnn")
        & pd.to_numeric(results["model_seed"], errors="coerce").eq(42)
    ].copy()
    expected_rows = {
        (protocol, fold)
        for protocol in ("P1", "P2", "P3", "P4")
        for fold in context.folds
    }
    observed_rows = {(str(row.protocol), int(row.fold)) for row in results.itertuples(index=False)}
    if observed_rows != expected_rows:
        raise ValueError(
            f"Matched pilot matrix incomplete: missing={sorted(expected_rows - observed_rows)}"
        )
    if not results["status"].astype(str).isin(
        {"success", "reused_canonical"}
    ).all():
        raise ValueError("Matched pilot registry contains unsupported statuses")
    if not audit["status"].eq("PASS").all() or not audit["exact_test_match"].all():
        raise ValueError("Matched pilot audit is not PASS")

    figures = [
        *_render_2x2(results, output_dir),
        *_render_fold_pairs(results, output_dir),
    ]
    contrasts = _contrast_frame(results)
    write_csv(output_dir / "matched_pilot_effect_contrasts.csv", contrasts)

    pivot = results.pivot(index="fold", columns="protocol", values="macro_f1")
    means = results.groupby("protocol")["macro_f1"].agg(["mean", "std", "count"])
    smoke = _smoke_metrics(context)
    exposure = pd.DataFrame(
        [
            {
                "Protocol": protocol,
                "Bearing seen": "yes" if bearing else "no",
                "Condition seen": "yes" if condition else "no",
                "Exact recordings seen": "no",
            }
            for protocol, (bearing, condition) in {
                "P1": (True, True),
                "P2": (False, True),
                "P3": (True, False),
                "P4": (False, False),
            }.items()
        ]
    )
    exact_audit = audit.loc[
        :,
        [
            "protocol",
            "fold",
            "test_condition",
            "test_windows",
            "test_id_hash",
            "p4_test_id_hash",
            "exact_test_match",
            "status",
        ],
    ].copy()
    fold_table = pivot.reset_index().copy()
    for protocol in ("P1", "P2", "P3", "P4"):
        fold_table[protocol] = fold_table[protocol].map(
            lambda value: f"{float(value):.4f}"
        )
    mean_table = pd.DataFrame(
        [
            {
                "Protocol": protocol,
                "Macro-F1 mean ± SD": (
                    f"{means.loc[protocol, 'mean']:.4f} ± "
                    f"{means.loc[protocol, 'std']:.4f}"
                ),
                "Folds": int(means.loc[protocol, "count"]),
            }
            for protocol in ("P1", "P2", "P3", "P4")
        ]
    )
    contrast_display = contrasts.copy()
    for column in CONTRASTS:
        contrast_display[column] = contrast_display[column].map(
            lambda value: f"{float(value):+.4f}"
        )
    fold_ranges = {
        protocol: float(pivot[protocol].max() - pivot[protocol].min())
        for protocol in pivot
    }
    unexpected = [
        (
            f"P4 > P3 in {int(((pivot['P4'] - pivot['P3']) > 0).sum())}/4 folds."
        ),
        (
            f"P4 > P2 in {int(((pivot['P4'] - pivot['P2']) > 0).sum())}/4 folds "
            "(a non-monotonic bearing-isolation pattern)."
        ),
        (
            "Fold Macro-F1 ranges: "
            + ", ".join(
                f"{protocol}={fold_ranges[protocol]:.3f}"
                for protocol in ("P1", "P2", "P3", "P4")
            )
            + "."
        ),
    ]
    if max(fold_ranges.values()) >= 0.15:
        unexpected.append(
            "At least one protocol shows strong fold heterogeneity "
            "(range >= 0.15 Macro-F1)."
        )
    if (pivot["P4"] > pivot["P1"]).any():
        unexpected.append(
            f"P4 > P1 in {int((pivot['P4'] > pivot['P1']).sum())}/4 folds."
        )

    smoke_warnings = smoke["warnings"] or ["none"]
    decision = "YES"
    if not smoke["checkpoint_replay_deterministic"] or not smoke["metrics_reproduced"]:
        decision = "NO"
    report_path = output_dir / "PROTOCOL_LADDER_MATCHED_PILOT_REPORT.md"
    report = "\n".join(
        [
            "# Protocol Ladder Matched-Test Pilot",
            "",
            "This pilot uses only Raw 1D-CNN and model seed 42. P4 is canonical "
            "reuse; P1, P2, and P3 contain four new fold-aligned trainings. No CWT "
            "model, additional seed, or full matrix was run.",
            "",
            "## 1. Smoke result",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Runtime | {smoke['runtime_seconds']:.3f} s |",
            f"| Peak GPU memory | {smoke['peak_gpu_memory_mb']:.1f} MB |",
            f"| Selected epoch | {smoke['selected_epoch']} |",
            f"| Validation Macro-F1 | {smoke['best_val_macro_f1']:.4f} |",
            f"| Test Macro-F1 | {smoke['macro_f1']:.4f} |",
            f"| Test accuracy | {smoke['accuracy']:.4f} |",
            f"| Balanced accuracy | {smoke['balanced_accuracy']:.4f} |",
            f"| Checkpoint deterministic replay | {smoke['checkpoint_replay_deterministic']} |",
            f"| Metric reproduction | {smoke['metrics_reproduced']} |",
            f"| Warnings | {', '.join(smoke_warnings)} |",
            "",
            "## 2. Matched-test design",
            "",
            "The experiment is a 2 × 2 factorial design: bearing identity seen/unseen "
            "during development crossed with the test operating condition seen/unseen "
            "during development. Every protocol uses exactly the corresponding P4 "
            "test IDs for each fold.",
            "",
            "## 3. Exact equality audit",
            "",
            _markdown_table(
                exact_audit,
                [
                    "protocol",
                    "fold",
                    "test_condition",
                    "test_windows",
                    "test_id_hash",
                    "p4_test_id_hash",
                    "exact_test_match",
                    "status",
                ],
            ),
            "",
            "## 4. Exposure audit",
            "",
            _markdown_table(
                exposure,
                [
                    "Protocol",
                    "Bearing seen",
                    "Condition seen",
                    "Exact recordings seen",
                ],
            ),
            "",
            "No training or validation split contains an exact test recording. "
            "All recording and source-window overlaps are zero.",
            "",
            "## 5. Raw 1D-CNN pilot results",
            "",
            _markdown_table(
                fold_table,
                ["fold", "P1", "P2", "P3", "P4"],
            ),
            "",
            "## 6. Mean results",
            "",
            _markdown_table(
                mean_table,
                ["Protocol", "Macro-F1 mean ± SD", "Folds"],
            ),
            "",
            "Means and SDs are descriptive summaries of four domain-level folds. "
            "They are not 16 independent observations.",
            "",
            "## 7. Effect contrasts",
            "",
            _markdown_table(
                contrast_display,
                ["fold", *CONTRASTS],
            ),
            "",
            "Each contrast is the stricter protocol score minus the less-isolated "
            "protocol score. Negative values indicate lower performance after "
            "isolation. Interaction is explicitly exploratory and equals "
            "P4 − P3 − P2 + P1.",
            "",
            "No independent-samples t-test, unclustered t-test, or formal "
            "significance claim is made.",
            "",
            "## 8. Unexpected findings",
            "",
            *[f"- {finding}" for finding in unexpected],
            "",
            "## 9. Pilot decision",
            "",
            f"FULL_MATRIX_READY = **{decision}**",
            "",
            "Human confirmation is still required. The full 3-model × 5-seed "
            "matrix was intentionally not started.",
            "",
        ]
    )
    report_path.write_text(report + "\n", encoding="utf-8")
    summary = {
        "status": "PASS",
        "full_matrix_ready": decision == "YES",
        "model": "raw_cnn",
        "model_seed": 42,
        "rows": len(results),
        "p4_reused_rows": int(results["status"].eq("reused_canonical").sum()),
        "figures": [path.relative_to(context.root).as_posix() for path in figures],
        "contrasts_path": (
            output_dir / "matched_pilot_effect_contrasts.csv"
        ).relative_to(context.root).as_posix(),
        "report_path": report_path.relative_to(context.root).as_posix(),
        "means": {
            protocol: {
                "macro_f1_mean": float(means.loc[protocol, "mean"]),
                "macro_f1_sd": float(means.loc[protocol, "std"]),
            }
            for protocol in ("P1", "P2", "P3", "P4")
        },
    }
    write_json(output_dir / "matched_pilot_summary.json", summary)
    return summary
