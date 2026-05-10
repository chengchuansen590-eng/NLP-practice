"""Prepare a reproducible GSM8K sample for math reasoning experiments."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def extract_gold_answer(raw_answer: str) -> Optional[str]:
    """Extract the GSM8K gold answer after the #### marker."""
    if not raw_answer:
        return None
    if "####" in raw_answer:
        answer = raw_answer.split("####")[-1].strip()
    else:
        answer = raw_answer.strip()
    answer = answer.replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", answer)
    return match.group(0) if match else None


def write_jsonl(records: Iterable[Dict[str, Any]], path: Path) -> None:
    """Write records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_gsm8k_test() -> List[Dict[str, Any]]:
    """Load the GSM8K test split from Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "缺少 datasets 依赖，请先运行：pip install -r requirements.txt"
        ) from exc

    try:
        dataset = load_dataset("openai/gsm8k", "main", split="test")
    except Exception as exc:
        raise RuntimeError(
            "无法加载 openai/gsm8k 数据集。请确认当前环境可以访问 Hugging Face，"
            "或提前配置好本地缓存。"
        ) from exc
    return list(dataset)


def build_sample(sample_size: int, seed: int) -> List[Dict[str, Any]]:
    """Sample examples deterministically from the GSM8K test set."""
    data = load_gsm8k_test()
    if sample_size <= 0:
        raise ValueError("sample_size 必须为正整数。")
    if sample_size > len(data):
        raise ValueError(f"sample_size={sample_size} 超过 test 集大小 {len(data)}。")

    rng = random.Random(seed)
    indices = rng.sample(range(len(data)), sample_size)
    records: List[Dict[str, Any]] = []
    for new_id, idx in enumerate(indices):
        item = data[idx]
        raw_answer = item.get("answer", "")
        records.append(
            {
                "id": new_id,
                "question": item.get("question", ""),
                "raw_answer": raw_answer,
                "gold_answer": extract_gold_answer(raw_answer),
            }
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a GSM8K test sample.")
    parser.add_argument("--sample_size", type=int, default=300, help="抽样数量。")
    parser.add_argument("--seed", type=int, default=42, help="随机种子。")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gsm8k_sample.jsonl"),
        help="输出 JSONL 路径。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        records = build_sample(args.sample_size, args.seed)
        write_jsonl(records, args.output)
    except Exception as exc:
        raise SystemExit(f"[prepare_data] 失败：{exc}") from exc
    print(f"已保存 {len(records)} 条样本到 {args.output}")


if __name__ == "__main__":
    main()
