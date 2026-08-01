#!/usr/bin/env python3
"""Zero-shot VQA evaluation using Qwen3-VL-8B-Thinking (no fine-tuning).

Evaluates the Thinking model as a baseline to compare against
fine-tuned Instruct + Best-of-N approaches.

The Thinking model generates <think>...</think> reasoning blocks
before the final answer. We strip the thinking block and evaluate
only the final answer with LingoJudge.

Example:
    python scripts/eval_vqa_thinking_baseline.py \
        --output_dir results/metrics/qwen3-8b-thinking-baseline
"""

import argparse
import csv
import json
import logging
import os
import re
import subprocess
import sys

import pandas as pd
import torch
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    Qwen3VLForConditionalGeneration,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)


# ─── LingoJudge Scorer ──────────────────────────────────────────────────

class LingoJudgeScorer:
    """Lightweight LingoJudge scorer."""

    def __init__(self, model_name="wayveai/Lingo-Judge", device="cuda:0", max_length=128):
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval().to(device)

    def score(self, question, references, prediction):
        pred = prediction.lower().strip()
        texts = [
            f"{self.tokenizer.cls_token}\nQuestion: {question}\n"
            f"Answer: {ref.lower().strip()}\nStudent: {pred}"
            for ref in references
        ]

        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_length
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.squeeze(-1)

        max_logit = logits.max().item()
        probability = torch.sigmoid(torch.tensor(max_logit)).item()
        return {
            "score": max_logit,
            "probability": probability,
            "correct": max_logit > 0.0,
        }


# ─── Answer Processing ───────────────────────────────────────────────────

def strip_thinking(text):
    """Remove thinking content from model output.

    The chat template adds <think> as part of the prompt, so the generated
    output only contains the thinking content + </think> + actual answer.
    We strip everything up to and including </think>.
    """
    # Case 1: Full <think>...</think> block in output
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Case 2: Only </think> in output (opening tag was in prompt)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    # Case 3: No </think> found — model ran out of tokens during thinking
    # In this case, the entire output is thinking content with no answer
    return cleaned.strip()


def truncate_answer(text, max_chars=120):
    """Truncate to first sentence or max_chars."""
    text = text.strip()
    for sep in [". ", ".\n", "! ", "!\n", "? ", "?\n"]:
        idx = text.find(sep)
        if idx != -1:
            text = text[: idx + 1]
            break
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0]
    return text.strip()


# ─── Data Loading ────────────────────────────────────────────────────────

def load_eval_data(eval_parquet, images_base):
    """Load eval questions from parquet."""
    df = pd.read_parquet(eval_parquet)
    grouped = df.groupby(["question_id", "segment_id"]).agg({
        "question": "first",
        "answer": list,
        "images": "first",
    }).reset_index()

    samples = []
    for _, row in grouped.iterrows():
        samples.append({
            "question_id": row["question_id"],
            "segment_id": row["segment_id"],
            "question": row["question"],
            "references": row["answer"],
            "frame_paths": [os.path.join(images_base, p) for p in row["images"]],
        })

    logger.info(f"Loaded {len(samples)} eval questions")
    return samples


# ─── Main Pipeline ───────────────────────────────────────────────────────

def run_evaluation(model, processor, judge, samples, min_pixels, max_pixels,
                   enable_thinking, max_new_tokens):
    """Run zero-shot evaluation."""
    predictions = []
    n_correct = 0
    n_thinking_blocks = 0

    for sample in tqdm(samples, desc="Thinking baseline"):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "video", "video": sample["frame_paths"], "fps": 1.0,
                 "min_pixels": min_pixels, "max_pixels": max_pixels},
                {"type": "text", "text": sample["question"]},
            ]},
        ]

        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
            enable_thinking=enable_thinking,
        )
        _, vid_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            videos=vid_inputs or None,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                no_repeat_ngram_size=3,
                repetition_penalty=1.1,
            )

        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        raw_answer = processor.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        # Strip thinking blocks if present
        has_thinking = "<think>" in raw_answer or "</think>" in raw_answer
        if has_thinking:
            n_thinking_blocks += 1
        final_answer = strip_thinking(raw_answer)
        final_answer = truncate_answer(final_answer)

        # Score with LingoJudge
        result = judge.score(sample["question"], sample["references"], final_answer)
        if result["correct"]:
            n_correct += 1

        predictions.append({
            "question_id": sample["question_id"],
            "segment_id": sample["segment_id"],
            "question": sample["question"],
            "answer": final_answer,
            "raw_answer": raw_answer[:500],  # truncate for storage
            "references": sample["references"],
            "had_thinking": has_thinking,
            "correct": result["correct"],
            "probability": result["probability"],
        })

    total = len(predictions)
    logger.info(f"\n{'='*60}")
    logger.info(f"Qwen3-VL-8B-Thinking Zero-Shot Results ({total} questions)")
    logger.info(f"{'='*60}")
    logger.info(f"  Accuracy:           {n_correct}/{total} ({100*n_correct/total:.1f}%)")
    logger.info(f"  Thinking blocks:    {n_thinking_blocks}/{total}")
    logger.info(f"  enable_thinking:    {enable_thinking}")
    logger.info(f"{'='*60}")

    return predictions


def save_results(predictions, output_dir, enable_thinking):
    """Save predictions and summary."""
    os.makedirs(output_dir, exist_ok=True)
    suffix = "thinking_on" if enable_thinking else "thinking_off"

    # CSV for benchmark
    csv_path = os.path.join(output_dir, f"thinking_baseline_{suffix}_predictions.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "segment_id", "answer"])
        writer.writeheader()
        for p in predictions:
            writer.writerow({
                "question_id": p["question_id"],
                "segment_id": p["segment_id"],
                "answer": p["answer"],
            })

    # JSON with full data
    json_path = os.path.join(output_dir, f"thinking_baseline_{suffix}_predictions.json")
    with open(json_path, "w") as f:
        json.dump(predictions, f, indent=2)

    # Summary
    total = len(predictions)
    n_correct = sum(1 for p in predictions if p["correct"])
    summary = {
        "model": "Qwen/Qwen3-VL-8B-Thinking",
        "fine_tuned": False,
        "enable_thinking": enable_thinking,
        "total_samples": total,
        "correct": n_correct,
        "accuracy": n_correct / total if total else 0,
        "thinking_blocks_found": sum(1 for p in predictions if p["had_thinking"]),
    }
    summary_path = os.path.join(output_dir, f"thinking_baseline_{suffix}_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved to {output_dir}")
    return csv_path


def run_benchmark(predictions_csv, benchmark_dir):
    """Run official LingoQA evaluate.py."""
    script = os.path.abspath(os.path.join(benchmark_dir, "evaluate.py"))
    if not os.path.exists(script):
        logger.warning(f"Benchmark script not found: {script}")
        return None

    cmd = [sys.executable, script,
           "--predictions_path", os.path.abspath(predictions_csv)]
    logger.info(f"Running benchmark: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300,
            cwd=os.path.abspath(benchmark_dir),
        )
        output = result.stdout + result.stderr
        logger.info(f"Benchmark output:\n{output}")

        for line in output.split("\n"):
            match = re.search(r"(\d+\.?\d*)%", line)
            if match and "benchmark" in line.lower():
                return float(match.group(1))
        for line in output.split("\n"):
            match = re.search(r"(\d+\.?\d*)%", line)
            if match:
                return float(match.group(1))
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
    return None


# ─── CLI ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Zero-shot VQA eval with Qwen3-VL-8B-Thinking",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_name", default="Qwen/Qwen3-VL-8B-Thinking")
    p.add_argument("--enable_thinking", action="store_true", default=True,
                    help="Enable thinking mode (default: True)")
    p.add_argument("--no_thinking", action="store_true",
                    help="Disable thinking mode")
    p.add_argument("--eval_parquet",
                    default="data/raw/lingoqa/evaluation/val.parquet")
    p.add_argument("--images_base",
                    default="data/raw/lingoqa/evaluation/")
    p.add_argument("--output_dir",
                    default="results/metrics/qwen3-8b-thinking-baseline")
    p.add_argument("--benchmark_dir",
                    default="evaluation/lingoqa_benchmark")
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=401408)
    p.add_argument("--max_samples", type=int, default=0,
                    help="Max samples (0=all)")
    p.add_argument("--max_new_tokens", type=int, default=512,
                    help="Max new tokens (higher for thinking)")
    p.add_argument("--judge_device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    enable_thinking = not args.no_thinking

    # Load model (no LoRA — zero-shot)
    logger.info(f"Loading {args.model_name} (zero-shot, no fine-tuning)...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()

    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    # Load LingoJudge
    logger.info("Loading LingoJudge scorer...")
    judge = LingoJudgeScorer(device=args.judge_device)

    # Load eval data
    samples = load_eval_data(args.eval_parquet, args.images_base)
    if args.max_samples > 0:
        samples = samples[:args.max_samples]
        logger.info(f"Limited to {len(samples)} samples")

    # Run evaluation
    predictions = run_evaluation(
        model, processor, judge, samples,
        args.min_pixels, args.max_pixels,
        enable_thinking, args.max_new_tokens,
    )

    # Save results
    csv_path = save_results(predictions, args.output_dir, enable_thinking)

    # Run official benchmark
    official_score = run_benchmark(csv_path, args.benchmark_dir)
    if official_score:
        logger.info(f"\nOfficial benchmark score: {official_score}%")

    logger.info("Done!")


if __name__ == "__main__":
    main()
