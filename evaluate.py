"""Evaluate experiment result JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read JSONL records."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def discover_result_files(result_dir: Path) -> List[Path]:
    """Find result files while excluding summaries and error samples."""
    return sorted(result_dir.glob("*_results.jsonl"))


def summarize(records: List[Dict[str, Any]], source_file: Path) -> Dict[str, Any]:
    """Compute aggregate metrics for one method."""
    total = len(records)
    correct = sum(1 for item in records if bool(item.get("correct")))
    extracted = sum(1 for item in records if item.get("pred_answer") is not None)
    times = [float(item.get("time", 0.0) or 0.0) for item in records]
    tokens = [float(item.get("output_tokens", 0) or 0) for item in records]
    method = records[0].get("method", source_file.stem.replace("_results", "")) if records else source_file.stem
    return {
        "method": method,
        "file": source_file.name,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "avg_time": sum(times) / total if total else 0.0,
        "avg_output_tokens": sum(tokens) / total if total else 0.0,
        "answer_extract_rate": extracted / total if total else 0.0,
    }


def print_table(df: pd.DataFrame) -> None:
    """Print a compact evaluation table."""
    if df.empty:
        print("未发现可评估的结果文件。")
        return
    display = df.copy()
    for col in ["accuracy", "avg_time", "avg_output_tokens", "answer_extract_rate"]:
        display[col] = display[col].map(lambda x: f"{x:.4f}")
    print(display.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate reasoning results.")
    parser.add_argument("--result_dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation_summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    if args.result_dir.exists():
        for path in discover_result_files(args.result_dir):
            records = read_jsonl(path)
            if records:
                rows.append(summarize(records, path))

    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print_table(df)
    print(f"评估汇总已保存到 {args.output}")


if __name__ == "__main__":
    main()
