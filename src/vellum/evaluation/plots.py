"""Publication-grade Matplotlib/Seaborn visual charts for Vellum's ablation benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from vellum.config import FIGURES_DIR, REPORTS_DIR

# Clean, colorblind-safe publication palette
PALETTE = ["#64748B", "#3B82F6", "#0EA5A4", "#4F46E5"]
SHORT_LABELS = {
    "bm25": "BM25-only",
    "dense": "Dense (bge-m3)",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + Rerank (Vellum)",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.10)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
        }
    )


def plot_retrieval_metrics(results: dict[str, object], output_dir: Path) -> Path:
    """Grouped bar chart of Recall@5, Recall@10, MRR, and NDCG@10 across all 4 ablation modes."""
    _configure_style()
    modes = results["modes"]
    metric_keys = [
        ("recall_at_5", "Recall@5"),
        ("recall_at_10", "Recall@10"),
        ("mrr", "MRR@10"),
        ("ndcg_at_10", "NDCG@10"),
    ]

    x = np.arange(len(metric_keys))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.8, 5.6), dpi=300)

    for idx, entry in enumerate(modes):
        vals = [entry["metrics"][k] for k, _ in metric_keys]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=entry["label"],
            color=PALETTE[idx % len(PALETTE)],
            edgecolor="#1E293B" if entry["mode"] == "hybrid_rerank" else "none",
            linewidth=1.1 if entry["mode"] == "hybrid_rerank" else 0.0,
            zorder=3,
        )
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if entry["mode"] == "hybrid_rerank" else "normal",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys], fontsize=10.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title(
        "Vellum 4-Way Retrieval Ablation — EU AI Act, GDPR & NIS2 Corpus (n=66 Answerable Queries)",
        pad=36,
    )
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=4,
        fontsize=8.6,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path = output_dir / "ablation_retrieval_metrics.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_safety_and_faithfulness(results: dict[str, object], output_dir: Path) -> Path:
    """Grouped bar chart of NLI Faithfulness, Citation Precision, Abstention Accuracy & Unanswerable Rejection."""
    _configure_style()
    modes = results["modes"]
    metric_keys = [
        ("faithfulness", "NLI Faithfulness"),
        ("citation_precision", "Citation Precision"),
        ("abstention_accuracy", "Abstention Accuracy\n(all n=84)"),
        ("unanswerable_rejection_rate", "Unanswerable Rejection\n(n=18 traps)"),
    ]

    x = np.arange(len(metric_keys))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.8, 5.6), dpi=300)

    for idx, entry in enumerate(modes):
        vals = [entry["metrics"][k] for k, _ in metric_keys]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=entry["label"],
            color=PALETTE[idx % len(PALETTE)],
            edgecolor="#1E293B" if entry["mode"] == "hybrid_rerank" else "none",
            linewidth=1.1 if entry["mode"] == "hybrid_rerank" else 0.0,
            zorder=3,
        )
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if entry["mode"] == "hybrid_rerank" else "normal",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys], fontsize=10.2)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title(
        "Hallucination Prevention & Verification — Faithfulness, Citations & Strict Abstention (n=84 Queries)",
        pad=36,
    )
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=4,
        fontsize=8.6,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path = output_dir / "ablation_safety_faithfulness.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_category_mrr_heatmap(results: dict[str, object], output_dir: Path) -> Path:
    """Heatmap of MRR across regulatory domains, cross-lingual HR->EN, and cross-regulation slices."""
    _configure_style()
    modes = results["modes"]
    categories = [
        ("ai_act", "EU AI Act\n(n=22)"),
        ("gdpr", "GDPR\n(n=22)"),
        ("nis2", "NIS2\n(n=16)"),
        ("cross_lingual_hr", "Cross-Lingual\nHR→EN (n=4)"),
        ("cross_regulation", "Cross-Reg\nMulti-Act (n=2)"),
    ]

    matrix = np.array(
        [[entry["category_mrr"].get(cat_key, 0.0) for cat_key, _ in categories] for entry in modes],
        dtype=np.float64,
    )
    row_labels = [entry["label"] for entry in modes]
    col_labels = [label for _, label in categories]

    fig, ax = plt.subplots(figsize=(9.8, 4.6), dpi=300)
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=1.2,
        linecolor="#FFFFFF",
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar_kws={"label": "Mean Reciprocal Rank (MRR@10)"},
        ax=ax,
    )
    ax.set_title("Retrieval MRR@10 by Regulatory Slice & Cross-Lingual Queries", pad=12)
    ax.tick_params(axis="y", rotation=0)

    out_path = output_dir / "category_mrr_heatmap.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_quality_vs_latency(results: dict[str, object], output_dir: Path) -> Path:
    """Two-panel figure: (Left) Abstention vs NDCG & p95 Latency; (Right) Per-Stage Mean Latency Breakdown."""
    _configure_style()
    modes = results["modes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=300)

    # Panel A: Quality vs p95 Latency with explicit collision-free offsets
    label_offsets = {
        "bm25": (10, -24),
        "dense": (12, 12),
        "hybrid": (14, -22),
        "hybrid_rerank": (-145, -34),
    }
    for idx, entry in enumerate(modes):
        m = entry["metrics"]
        x_lat = m["latency_p95_ms"]
        y_ndcg = m["ndcg_at_10"]
        abst = m["abstention_accuracy"]
        is_best = entry["mode"] == "hybrid_rerank"
        ax1.scatter(
            x_lat,
            y_ndcg,
            s=230 if is_best else 145,
            color=PALETTE[idx % len(PALETTE)],
            edgecolors="#0F172A" if is_best else "#FFFFFF",
            linewidths=1.6,
            zorder=4,
        )
        dx, dy = label_offsets.get(entry["mode"], (10, 8))
        ax1.annotate(
            f"{SHORT_LABELS[entry['mode']]}\nNDCG={y_ndcg:.3f} | Abst={abst:.2f} | {x_lat:.0f}ms",
            (x_lat, y_ndcg),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            fontweight="bold" if is_best else "normal",
            color="#0F172A",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.8},
        )

    ax1.set_xlabel("End-to-End p95 Latency (ms)")
    ax1.set_ylabel("NDCG@10")
    ax1.set_ylim(0.87, 1.03)
    ax1.set_xlim(0, max(e["metrics"]["latency_p95_ms"] for e in modes) * 1.18)
    ax1.set_title("Quality, Safety & Latency Trade-off (RTX 3060 FP16)")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Stacked mean stage latency
    stage_specs = [
        ("bm25_ms", "BM25", "#64748B"),
        ("dense_ms", "Dense (bge-m3)", "#3B82F6"),
        ("fusion_ms", "RRF Fusion", "#0EA5A4"),
        ("rerank_ms", "Reranker (bge-v2-m3)", "#4F46E5"),
        ("verification_ms", "NLI Verifier", "#F59E0B"),
    ]
    y_pos = np.arange(len(modes))
    lefts = np.zeros(len(modes))

    for key, label, color in stage_specs:
        vals = np.array([entry["stage_mean_ms"].get(key, 0.0) for entry in modes])
        ax2.barh(y_pos, vals, left=lefts, height=0.50, label=label, color=color, zorder=3)
        lefts += vals

    for idx, total in enumerate(lefts):
        ax2.text(total + 6, idx, f"{total:.1f} ms", va="center", fontsize=8.8, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([SHORT_LABELS[e["mode"]] for e in modes], fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Stage Latency (ms)")
    ax2.set_xlim(0, max(lefts) * 1.28 if len(lefts) else 100)
    ax2.set_title("Per-Stage Latency Decomposition (Mean ms)")
    ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", loc="upper right", fontsize=8.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out_path = output_dir / "quality_vs_latency.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_figures(
    results: dict[str, object] | None = None,
    results_json_path: Path | None = None,
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate all publication-grade figures into reports/figures/."""
    if results is None:
        src = results_json_path or (REPORTS_DIR / "ablation_results.json")
        results = json.loads(src.read_text(encoding="utf-8"))

    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_retrieval_metrics(results, output_dir),
        plot_safety_and_faithfulness(results, output_dir),
        plot_category_mrr_heatmap(results, output_dir),
        plot_quality_vs_latency(results, output_dir),
    ]
