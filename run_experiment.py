"""Run Direct Answer, CoT, and Self-Consistency inference on GSM8K samples."""

from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm


DEFAULT_MODEL_PATH = "models/Qwen2.5-0.5B-Instruct"

DIRECT_SYSTEM_PROMPT = "You are a careful math assistant. Answer only with the final numeric answer."
DIRECT_USER_PROMPT = (
    "Solve the following math problem. Do not provide reasoning. "
    "Only output the final numeric answer.\n\nQuestion: {question}\n\nAnswer:"
)

COT_SYSTEM_PROMPT = "You are a careful math assistant. Solve math problems step by step."
COT_USER_PROMPT = (
    "Solve the following math problem step by step. "
    "At the end, you must write exactly: Final Answer: number\n\n"
    "Question: {question}\n\nReasoning:"
)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read JSONL records."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def append_jsonl(record: Dict[str, Any], path: Path) -> None:
    """Append one JSON-serializable record to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_answer(answer: Any) -> Optional[str]:
    """Normalize numeric answers for exact string comparison."""
    if answer is None:
        return None
    text = str(answer).strip().replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    num = match.group(0)
    if "." in num:
        num = num.rstrip("0").rstrip(".")
    return num


def extract_answer(text: str) -> Optional[str]:
    """Extract 'Final Answer:' first; otherwise use the last number."""
    if not text:
        return None
    clean = text.replace(",", "")
    final_patterns = [
        r"Final\s*Answer\s*[:：]\s*(-?\d+(?:\.\d+)?)",
        r"final\s*answer\s*[:：]\s*(-?\d+(?:\.\d+)?)",
        r"答案\s*[:：]\s*(-?\d+(?:\.\d+)?)",
    ]
    for pattern in final_patterns:
        matches = re.findall(pattern, clean, flags=re.IGNORECASE)
        if matches:
            return normalize_answer(matches[-1])
    numbers = re.findall(r"-?\d+(?:\.\d+)?", clean)
    return normalize_answer(numbers[-1]) if numbers else None


def build_messages(question: str, method: str) -> List[Dict[str, str]]:
    """Build chat messages for each prompting method."""
    if method == "direct":
        return [
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
            {"role": "user", "content": DIRECT_USER_PROMPT.format(question=question)},
        ]
    return [
        {"role": "system", "content": COT_SYSTEM_PROMPT},
        {"role": "user", "content": COT_USER_PROMPT.format(question=question)},
    ]


def build_prompt(tokenizer: Any, messages: Sequence[Dict[str, str]]) -> str:
    """Convert messages to the model-specific chat prompt."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def resolve_device(device_arg: str, allow_cpu: bool) -> torch.device:
    """Resolve the requested device and refuse accidental full CPU runs."""
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("User specified cuda, but torch.cuda.is_available() is False.")
        return torch.device("cuda")

    if device_arg == "cpu":
        if not allow_cpu:
            raise RuntimeError("CPU device was requested, but --allow_cpu was not specified.")
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError(
        "CUDA was not detected. Please install CUDA-enabled PyTorch, "
        "or pass --allow_cpu only for debugging."
    )


def print_device_info(device: torch.device) -> None:
    """Print device diagnostics before model loading."""
    print(f"[Device] Using device: {device}")
    if device.type == "cuda":
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[Device] CUDA version from torch: {torch.version.cuda}")


def load_model_and_tokenizer(model_name: str, device: torch.device) -> Tuple[Any, Any]:
    """Load a local Hugging Face model and move it to the selected device."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Missing transformers. Please install dependencies first.") from exc

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=dtype,
        )
        model = model.to(device)
        model.eval()
    except Exception:
        print("[Model Load Error] Full traceback:")
        traceback.print_exc()
        raise

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


def generate_once(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    do_sample: bool,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> Tuple[str, int]:
    """Generate one model output and return text plus generated token count."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[-1]

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update({"temperature": temperature, "top_p": top_p})

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    generated_ids = output_ids[0][input_len:]
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return output_text, int(generated_ids.numel())


def majority_vote(answers: Sequence[Optional[str]]) -> Optional[str]:
    """Return the most common extracted answer, ignoring missing answers."""
    valid_answers = [answer for answer in answers if answer is not None]
    if not valid_answers:
        return None
    return Counter(valid_answers).most_common(1)[0][0]


def run_direct_or_cot(
    item: Dict[str, Any],
    method: str,
    model: Any,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Run one deterministic Direct or CoT example."""
    messages = build_messages(item["question"], method)
    prompt = build_prompt(tokenizer, messages)
    max_new_tokens = 64 if method == "direct" else 512
    start = time.perf_counter()
    output, output_tokens = generate_once(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    elapsed = time.perf_counter() - start
    pred_answer = extract_answer(output)
    gold_answer = normalize_answer(item.get("gold_answer"))
    return {
        "id": item.get("id"),
        "question": item.get("question"),
        "gold_answer": gold_answer,
        "method": method,
        "prompt": prompt,
        "output": output,
        "pred_answer": pred_answer,
        "correct": pred_answer is not None and pred_answer == gold_answer,
        "time": elapsed,
        "output_tokens": output_tokens,
    }


def run_self_consistency(
    item: Dict[str, Any],
    sample_num: int,
    model: Any,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Run sampled CoT multiple times and vote over extracted answers."""
    messages = build_messages(item["question"], "cot")
    prompt = build_prompt(tokenizer, messages)
    outputs: List[str] = []
    sample_answers: List[Optional[str]] = []
    total_tokens = 0
    start = time.perf_counter()
    for _ in range(sample_num):
        output, output_tokens = generate_once(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        outputs.append(output)
        sample_answers.append(extract_answer(output))
        total_tokens += output_tokens
    elapsed = time.perf_counter() - start
    pred_answer = majority_vote(sample_answers)
    gold_answer = normalize_answer(item.get("gold_answer"))
    return {
        "id": item.get("id"),
        "question": item.get("question"),
        "gold_answer": gold_answer,
        "method": "self_consistency",
        "prompt": prompt,
        "outputs": outputs,
        "sample_answers": sample_answers,
        "pred_answer": pred_answer,
        "correct": pred_answer is not None and pred_answer == gold_answer,
        "time": elapsed,
        "output_tokens": total_tokens,
    }


def result_path(output_dir: Path, method: str, sample_num: int) -> Path:
    """Build the output result path for a method."""
    if method == "self_consistency":
        return output_dir / f"self_consistency_{sample_num}_results.jsonl"
    return output_dir / f"{method}_results.jsonl"


def run_method(
    method: str,
    data: Sequence[Dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: torch.device,
    output_dir: Path,
    sample_num: int,
) -> None:
    """Run and save one experimental method."""
    path = result_path(output_dir, method, sample_num)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    for item in tqdm(data, desc=f"Running {method}"):
        try:
            if method == "self_consistency":
                record = run_self_consistency(item, sample_num, model, tokenizer, device)
            else:
                record = run_direct_or_cot(item, method, model, tokenizer, device)
        except Exception as exc:
            gold_answer = normalize_answer(item.get("gold_answer"))
            record = {
                "id": item.get("id"),
                "question": item.get("question"),
                "gold_answer": gold_answer,
                "method": method,
                "prompt": "",
                "output": "",
                "pred_answer": None,
                "correct": False,
                "time": 0.0,
                "output_tokens": 0,
                "error": str(exc),
            }
            if method == "self_consistency":
                record["outputs"] = []
                record["sample_answers"] = []
        append_jsonl(record, path)
    print(f"{method} results saved to {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GSM8K reasoning experiments.")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data_path", type=Path, default=Path("data/gsm8k_sample.jsonl"))
    parser.add_argument(
        "--method",
        choices=["direct", "cot", "self_consistency", "all"],
        default="all",
    )
    parser.add_argument("--sample_num", type=int, default=5)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Allow CPU inference for debugging when CUDA is unavailable or --device cpu is used.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sample_num <= 0:
        raise SystemExit("[run_experiment] sample_num must be a positive integer.")
    if not args.data_path.exists():
        raise SystemExit(
            f"[run_experiment] Data file not found: {args.data_path}. "
            "Please run scripts/prepare_data.py first."
        )

    try:
        device = resolve_device(args.device, args.allow_cpu)
        print_device_info(device)
        tokenizer, model = load_model_and_tokenizer(args.model_name, device)
        print(f"[Model] Loaded local model from: {args.model_name}")
    except Exception:
        raise SystemExit("[run_experiment] Failed before inference. See traceback above.")

    data = read_jsonl(args.data_path)
    if args.max_samples is not None:
        data = data[: args.max_samples]
    if not data:
        raise SystemExit("[run_experiment] Empty data, cannot run experiment.")

    methods = ["direct", "cot", "self_consistency"] if args.method == "all" else [args.method]
    for method in methods:
        run_method(method, data, model, tokenizer, device, args.output_dir, args.sample_num)


if __name__ == "__main__":
    main()
