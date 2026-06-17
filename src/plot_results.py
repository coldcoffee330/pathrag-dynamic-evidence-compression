#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the four Baseline-vs-Compression benchmark figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE_ORDER = ["baseline", "compression"]
PHASE_LABELS = {"baseline": "Baseline", "compression": "Compression"}
PHASE_COLORS = {"baseline": "#4C78A8", "compression": "#E07A5F"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot compact PathRAG benchmark results.")
    parser.add_argument("--input", required=True, help="Path to samples.csv")
    parser.add_argument("--output-dir", required=True, help="Directory for PNG figures")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "phase",
        "sample_index",
        "quality_final_score",
        "final_prompt_tokens",
        "e2e_ttft_seconds",
        "query_analysis_seconds",
        "retrieval_context_seconds",
        "context_processing_seconds",
        "model_serving_ttft_seconds",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    phases = set(df["phase"].astype(str))
    unexpected = sorted(phases - set(PHASE_ORDER))
    missing_phases = sorted(set(PHASE_ORDER) - phases)
    if unexpected or missing_phases:
        raise ValueError(
            f"Expected phases={PHASE_ORDER}; missing={missing_phases}; unexpected={unexpected}"
        )
    numeric_cols = sorted(required - {"phase"})
    for column in numeric_cols:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def prepare_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_boxplot(
    df: pd.DataFrame,
    column: str,
    ylabel: str,
    title: str,
    output: Path,
    dpi: int,
    *,
    valid_quality_only: bool = False,
) -> None:
    arrays: list[np.ndarray] = []
    phases: list[str] = []
    for phase in PHASE_ORDER:
        subset = df[df["phase"] == phase]
        if valid_quality_only and "judge_valid" in subset.columns:
            subset = subset[subset["judge_valid"].astype(str).str.lower().isin({"true", "1"})]
        values = subset[column].dropna().to_numpy(dtype=float)
        if not values.size:
            raise ValueError(f"No values for phase={phase}, column={column}")
        arrays.append(values)
        phases.append(phase)

    fig, ax = plt.subplots(figsize=(5.6, 4.1))
    kwargs = {
        "patch_artist": True,
        "widths": 0.52,
        "showmeans": True,
        "meanprops": {
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 4.5,
        },
        "medianprops": {"color": "black", "linewidth": 1.4},
        "whiskerprops": {"linewidth": 1.0},
        "capprops": {"linewidth": 1.0},
        "flierprops": {
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": "white",
            "markeredgecolor": "#666666",
            "alpha": 0.8,
        },
    }
    labels = [PHASE_LABELS[phase] for phase in phases]
    try:
        box = ax.boxplot(arrays, tick_labels=labels, **kwargs)
    except TypeError:  # Matplotlib <= 3.8
        box = ax.boxplot(arrays, labels=labels, **kwargs)
    for patch, phase in zip(box["boxes"], phases):
        patch.set_facecolor(PHASE_COLORS[phase])
        patch.set_alpha(0.76)
        patch.set_edgecolor("#333333")

    ymax = max(float(np.nanmax(values)) for values in arrays)
    yrange = max(1e-9, ymax - min(float(np.nanmin(values)) for values in arrays))
    for position, values in enumerate(arrays, start=1):
        mean = float(np.mean(values))
        ax.text(
            position,
            ymax + 0.045 * yrange,
            f"mean={mean:.3f}\nn={len(values)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(top=ymax + 0.18 * yrange)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_ylabel(ylabel)
    prepare_axes(ax)
    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_ttft_breakdown(df: pd.DataFrame, output: Path, dpi: int) -> None:
    components = [
        ("query_analysis_seconds", "Query Analysis", "#6C5CE7"),
        ("retrieval_context_seconds", "Retrieval & Context", "#4C78A8"),
        ("context_processing_seconds", "Context Processing", "#E9A23B"),
        ("model_serving_ttft_seconds", "Model-Serving TTFT", "#2A9D8F"),
    ]
    grouped = df.groupby("phase", sort=False)
    x = np.arange(len(PHASE_ORDER))
    bottom = np.zeros(len(PHASE_ORDER), dtype=float)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for column, label, color in components:
        values = np.array(
            [float(grouped.get_group(phase)[column].mean()) for phase in PHASE_ORDER],
            dtype=float,
        )
        ax.bar(
            x,
            values,
            bottom=bottom,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            width=0.58,
        )
        bottom += values

    measured = np.array(
        [float(grouped.get_group(phase)["e2e_ttft_seconds"].mean()) for phase in PHASE_ORDER]
    )
    ax.scatter(
        x,
        measured,
        marker="D",
        s=48,
        facecolors="white",
        edgecolors="#222222",
        zorder=5,
        label="Measured E2E TTFT",
    )
    max_value = max(float(measured.max()), float(bottom.max()), 1e-6)
    for position, value in zip(x, measured):
        ax.text(position, value + 0.025 * max_value, f"{value:.2f}s", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([PHASE_LABELS[phase] for phase in PHASE_ORDER])
    ax.set_ylabel("Mean latency (seconds)")
    ax.set_title("Mean End-to-End TTFT Breakdown", fontsize=12, pad=10)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_ylim(top=max_value * 1.16)
    prepare_axes(ax)
    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_results(input_path)

    save_boxplot(
        df,
        "quality_final_score",
        "Quality score (0-10)",
        "Reference-First Answer Quality",
        output_dir / "boxplot_quality.png",
        args.dpi,
        valid_quality_only=True,
    )
    save_boxplot(
        df,
        "final_prompt_tokens",
        "Final prompt tokens",
        "Final Prompt Length",
        output_dir / "boxplot_prompt_tokens.png",
        args.dpi,
    )
    save_boxplot(
        df,
        "e2e_ttft_seconds",
        "End-to-end TTFT (seconds)",
        "End-to-End Time to First Token",
        output_dir / "boxplot_e2e_ttft.png",
        args.dpi,
    )
    save_ttft_breakdown(df, output_dir / "e2e_ttft_breakdown_mean.png", args.dpi)
    print(f"Generated four figures in {output_dir}")


if __name__ == "__main__":
    main()
