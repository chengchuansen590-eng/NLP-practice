"""Plot evaluation metrics for the reasoning experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


METRICS: Dict[str, Dict[str, str]] = {
    "accuracy": {
        "title": "Accuracy Comparison",
        "ylabel": "Accuracy",
        "filename": "accuracy_comparison.png",
    },
    "avg_time": {
        "title": "Average Inference Time",
        "ylabel": "Seconds per Question",
        "filename": "time_comparison.png",
    },
    "avg_output_tokens": {
        "title": "Average Output Tokens",
        "ylabel": "Tokens per Question",
        "filename": "token_comparison.png",
    },
    "answer_extract_rate": {
        "title": "Answer Extraction Rate",
        "ylabel": "Rate",
        "filename": "answer_extract_rate.png",
    },
}


def plot_metric(df: pd.DataFrame, metric: str, output_dir: Path) -> None:
    """Plot a single bar chart."""
    config = METRICS[metric]
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(df["method"], df[metric], color=["#4C78A8", "#F58518", "#54A24B"][: len(df)])
    plt.title(config["title"], fontsize=14)
    plt.xlabel("Method")
    plt.ylabel(config["ylabel"])
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=15, ha="right")
    for bar in bars:
        value = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / config["filename"]
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"已保存图表：{out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot evaluation results.")
    parser.add_argument("--summary", type=Path, default=Path("results/evaluation_summary.csv"))
    parser.add_argument("--output_dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.summary.exists():
        raise SystemExit(f"[plot_results] 未找到 {args.summary}，请先运行 scripts/evaluate.py。")
    df = pd.read_csv(args.summary)
    if df.empty:
        raise SystemExit("[plot_results] evaluation_summary.csv 为空，无法绘图。")
    for metric in METRICS:
        if metric not in df.columns:
            raise SystemExit(f"[plot_results] 缺少指标列：{metric}")
        plot_metric(df, metric, args.output_dir)


if __name__ == "__main__":
    main()
