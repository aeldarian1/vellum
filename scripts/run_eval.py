"""CLI entry point to execute Vellum's 4-way ablation benchmark and generate publication figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from vellum.config import DEFAULT_CONFIG
from vellum.evaluation.benchmark import run_ablation_benchmark
from vellum.evaluation.plots import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Vellum's 4-way ablation benchmark and export reports & figures."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_CONFIG.eval_dir / "golden_dataset.jsonl",
        help="Path to golden_dataset.jsonl",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir,
        help="Output directory for ablation_results.json and evaluation_report.md",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_CONFIG.figures_dir,
        help="Output directory for PNG charts.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenerate figures from existing reports/ablation_results.json without re-running models.",
    )
    args = parser.parse_args()

    if args.plots_only:
        paths = generate_all_figures(
            results_json_path=args.reports_dir / "ablation_results.json",
            output_dir=args.figures_dir,
        )
    else:
        results = run_ablation_benchmark(
            config=DEFAULT_CONFIG,
            dataset_path=args.dataset,
            reports_dir=args.reports_dir,
            verify_nli=True,
        )
        paths = generate_all_figures(results=results, output_dir=args.figures_dir)

    print("[Vellum Eval] Generated figures:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
