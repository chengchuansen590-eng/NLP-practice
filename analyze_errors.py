"""Collect wrong predictions for manual error analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


MAX_OUTPUT_CHARS = 1200


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read JSONL records."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def truncate_text(text: Any, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Keep CSV cells readable by truncating long generations."""
    if isinstance(text, list):
        text = "\n\n--- SAMPLE ---\n\n".join(str(x) for x in text)
    text = "" if text is None else str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def collect_errors(result_dir: Path, max_per_method: int) -> List[Dict[str, Any]]:
    """Collect up to N wrong samples per method from result files."""
    rows: List[Dict[str, Any]] = []
    for path in sorted(result_dir.glob("*_results.jsonl")):
        records = read_jsonl(path)
        if not records:
            continue
        method = records[0].get("method", path.stem.replace("_results", ""))
        count = 0
        for item in records:
            if bool(item.get("correct")):
                continue
            output = item.get("outputs") if "outputs" in item else item.get("output")
            rows.append(
                {
                    "id": item.get("id"),
                    "method": method,
                    "question": item.get("question"),
                    "gold_answer": item.get("gold_answer"),
                    "pred_answer": item.get("pred_answer"),
                    "output": truncate_text(output),
                    "error_type": "",
                    "comment": "",
                }
            )
            count += 1
            if count >= max_per_method:
                break
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export wrong examples for error analysis.")
    parser.add_argument("--result_dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/error_samples.csv"))
    parser.add_argument("--max_per_method", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_errors(args.result_dir, args.max_per_method)
    df = pd.DataFrame(
        rows,
        columns=[
            "id",
            "method",
            "question",
            "gold_answer",
            "pred_answer",
            "output",
            "error_type",
            "comment",
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"已保存 {len(df)} 条错误样本到 {args.output}")


if __name__ == "__main__":
    main()
