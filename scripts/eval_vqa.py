#!/usr/bin/env python3
"""Evaluate VQA checkpoints on the official LingoQA benchmark.

Loads base model + LoRA adapter, generates predictions, runs Lingo-Judge.

Example:
    python scripts/eval_vqa.py \
        --model_family qwen2.5-vl \
        --model_name Qwen/Qwen2.5-VL-3B-Instruct \
        --checkpoint results/checkpoints/qwen2.5-3b-vqa/checkpoint-200 \
        --output_dir results/metrics/qwen2.5-3b-vqa
"""

import argparse
import csv
import importlib
import json
import logging
import os
import re
import subprocess
import sys
from glob import glob

import pandas as pd
import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "qwen2.5-vl": {
        "class_name": "Qwen2_5_VLForConditionalGeneration",
    },
    "qwen3-vl": {
        "class_name": "Qwen3VLForConditionalGeneration",
    },
}

SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)


def truncate_answer(text, max_chars=120):
    """Truncate to first sentence or max_chars."""
    text = text.strip()
    for sep in [". ", ".\n", "! ", "!\n", "? ", "?\n"]:
        idx = text.find(sep)
        if idx != -1:
            text = text[: idx + 1]
            break
    else:
        if text and text[-1] in ".!?":
            pass
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0]
    return text.strip()


def load_eval_data(eval_parquet, images_base):
    """Load 500 unique questions from eval parquet."""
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


def generate_predictions(model, processor, samples, min_pixels, max_pixels,
                         max_new_tokens=64):
    predictions = []
    for sample in tqdm(samples, desc="Generating"):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "video", "video": sample["frame_paths"], "fps": 1.0,
                 "min_pixels": min_pixels, "max_pixels": max_pixels},
                {"type": "text", "text": sample["question"]},
            ]},
        ]

        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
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
        answer = processor.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()
        answer = truncate_answer(answer)

        predictions.append({
            "question_id": sample["question_id"],
            "segment_id": sample["segment_id"],
            "question": sample["question"],
            "answer": answer,
            "references": sample["references"],
        })

    return predictions


def save_predictions(predictions, csv_path, json_path):
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "segment_id", "answer"])
        writer.writeheader()
        for p in predictions:
            writer.writerow({
                "question_id": p["question_id"],
                "segment_id": p["segment_id"],
                "answer": p["answer"],
            })
    with open(json_path, "w") as f:
        json.dump(predictions, f, indent=2)
    logger.info(f"Saved {len(predictions)} predictions to {csv_path}")


def run_benchmark(predictions_csv, benchmark_dir):
    """Run official LingoQA evaluate.py and return score."""
    script = os.path.abspath(os.path.join(benchmark_dir, "evaluate.py"))
    if not os.path.exists(script):
        logger.error(f"Benchmark script not found: {script}")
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
    except subprocess.TimeoutExpired:
        logger.error("Benchmark timed out")
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
    return None


def evaluate_checkpoint(checkpoint_path, model_cls, model_name, processor,
                        eval_samples, output_dir, benchmark_dir,
                        min_pixels, max_pixels):
    name = os.path.basename(checkpoint_path)
    logger.info(f"Evaluating {name}...")

    model = model_cls.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model = model.merge_and_unload()
    model.eval()

    predictions = generate_predictions(
        model, processor, eval_samples, min_pixels, max_pixels
    )

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{name}_predictions.csv")
    json_path = os.path.join(output_dir, f"{name}_predictions.json")
    save_predictions(predictions, csv_path, json_path)

    score = run_benchmark(csv_path, benchmark_dir)

    del model
    torch.cuda.empty_cache()
    return {"checkpoint": name, "score": score, "predictions_csv": csv_path}


def find_checkpoints(checkpoint_dir):
    checkpoints = []
    for path in glob(os.path.join(checkpoint_dir, "checkpoint-*")):
        if os.path.isdir(path):
            match = re.search(r"checkpoint-(\d+)", os.path.basename(path))
            if match:
                checkpoints.append((int(match.group(1)), path))
    return sorted(checkpoints)


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate VQA checkpoints on LingoQA benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_family", required=True,
                    choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--model_name", required=True)
    p.add_argument("--checkpoint", default=None,
                    help="Single checkpoint path")
    p.add_argument("--checkpoint_dir", default=None,
                    help="Directory with checkpoint-* subdirs")
    p.add_argument("--eval_parquet",
                    default="data/raw/lingoqa/evaluation/val.parquet")
    p.add_argument("--images_base",
                    default="data/raw/lingoqa/evaluation/")
    p.add_argument("--output_dir", default="results/metrics/vqa")
    p.add_argument("--benchmark_dir",
                    default="evaluation/lingoqa_benchmark")
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=401408)
    p.add_argument("--max_samples", type=int, default=0, help="Max samples to evaluate (0=all)")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint and not args.checkpoint_dir:
        logger.error("Specify --checkpoint or --checkpoint_dir")
        sys.exit(1)

    reg = MODEL_REGISTRY[args.model_family]
    model_cls = getattr(importlib.import_module("transformers"), reg["class_name"])

    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    eval_samples = load_eval_data(args.eval_parquet, args.images_base)
    if args.max_samples > 0:
        eval_samples = eval_samples[:args.max_samples]
        logger.info(f"Limited to {len(eval_samples)} samples")

    if args.checkpoint:
        checkpoints = [(0, args.checkpoint)]
    else:
        checkpoints = find_checkpoints(args.checkpoint_dir)
        if not checkpoints:
            logger.error(f"No checkpoints in {args.checkpoint_dir}")
            sys.exit(1)
        logger.info(f"Found checkpoints: {[s for s, _ in checkpoints]}")

    results = []
    for step, path in checkpoints:
        r = evaluate_checkpoint(
            path, model_cls, args.model_name, processor,
            eval_samples, args.output_dir, args.benchmark_dir,
            args.min_pixels, args.max_pixels,
        )
        r["step"] = step
        results.append(r)
        logger.info(f"  {r['checkpoint']}: {r['score']}%")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    logger.info("\n" + "=" * 50)
    logger.info("RESULTS")
    logger.info("=" * 50)
    for r in results:
        s = f"{r['score']:.1f}%" if r["score"] else "N/A"
        logger.info(f"  {r['checkpoint']}: {s}")
    best = max(results, key=lambda r: r["score"] or 0)
    if best["score"]:
        logger.info(f"\nBest: {best['checkpoint']} ({best['score']:.1f}%)")


if __name__ == "__main__":
    main()
