#!/usr/bin/env python3
"""VQA v3: Post-hoc evaluation of checkpoints on LingoQA official benchmark.

Evaluates one or all checkpoints by:
1. Loading base model + LoRA adapter
2. Generating predictions on 500-question test set
3. Applying answer truncation
4. Running official LingoQA benchmark (evaluate.py)
"""

import argparse
import csv
import json
import logging
import os
import re
import subprocess
import sys
from glob import glob

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)


def truncate_answer(text, max_chars=120):
    """Truncate to first sentence or max_chars, whichever is shorter."""
    text = text.strip()
    # Find first sentence boundary (must be followed by space/newline to avoid
    # cutting at decimal points like "3.5 mph")
    for sep in [". ", ".\n", "! ", "!\n", "? ", "?\n"]:
        idx = text.find(sep)
        if idx != -1:
            text = text[: idx + 1]
            break
    else:
        # No sentence boundary found — check if text ends with sentence-ending punct
        if text and text[-1] in ".!?":
            pass  # Already a complete sentence
    if len(text) > max_chars:
        # Truncate at word boundary
        truncated = text[:max_chars].rsplit(" ", 1)
        text = truncated[0] if len(truncated) > 1 else text[:max_chars]
    return text.strip()


def load_eval_data(eval_parquet, images_base):
    """Load evaluation data, grouping by (question_id, segment_id) for unique questions."""
    df = pd.read_parquet(eval_parquet)
    logger.info(f"Loaded {len(df)} rows from {eval_parquet}")

    # Group by (question_id, segment_id) to get unique questions with multi-references
    grouped = df.groupby(["question_id", "segment_id"]).agg({
        "question": "first",
        "answer": list,
        "images": "first",
    }).reset_index()

    logger.info(f"Unique questions: {len(grouped)}")

    samples = []
    for _, row in grouped.iterrows():
        frame_paths = [os.path.join(images_base, p) for p in row["images"]]
        samples.append({
            "question_id": row["question_id"],
            "segment_id": row["segment_id"],
            "question": row["question"],
            "references": row["answer"],
            "frame_paths": frame_paths,
        })

    return samples


def generate_predictions(model, processor, samples, max_new_tokens=64, batch_size=1,
                         min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28):
    """Generate predictions for all samples."""
    predictions = []

    for i in tqdm(range(0, len(samples), batch_size), desc="Generating"):
        batch_samples = samples[i : i + batch_size]

        for sample in batch_samples:
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": sample["frame_paths"],
                            "fps": 1.0,
                            "min_pixels": min_pixels,
                            "max_pixels": max_pixels,
                        },
                        {"type": "text", "text": sample["question"]},
                    ],
                },
            ]

            text = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = processor(
                text=[text],
                images=image_inputs if image_inputs else None,
                videos=video_inputs if video_inputs else None,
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

            # Decode only generated tokens (skip input)
            generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
            answer = processor.tokenizer.decode(
                generated_ids, skip_special_tokens=True
            ).strip()

            # Apply answer truncation
            answer = truncate_answer(answer)

            predictions.append({
                "question_id": sample["question_id"],
                "segment_id": sample["segment_id"],
                "question": sample["question"],
                "answer": answer,
                "references": sample["references"],
            })

    return predictions


def save_predictions_csv(predictions, output_path):
    """Save predictions in official LingoQA benchmark format."""
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "segment_id", "answer"])
        writer.writeheader()
        for pred in predictions:
            writer.writerow({
                "question_id": pred["question_id"],
                "segment_id": pred["segment_id"],
                "answer": pred["answer"],
            })
    logger.info(f"Saved {len(predictions)} predictions to {output_path}")


def run_official_benchmark(predictions_csv, benchmark_dir):
    """Run official LingoQA benchmark evaluate.py and return score."""
    evaluate_script = os.path.abspath(os.path.join(benchmark_dir, "evaluate.py"))
    if not os.path.exists(evaluate_script):
        logger.error(f"Official benchmark script not found: {evaluate_script}")
        return None

    cmd = [
        sys.executable, evaluate_script,
        "--predictions_path", os.path.abspath(predictions_csv),
    ]
    logger.info(f"Running official benchmark: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300, cwd=os.path.abspath(benchmark_dir)
        )
        output = result.stdout + result.stderr
        logger.info(f"Benchmark output:\n{output}")

        # Parse score from output
        for line in output.split("\n"):
            match = re.search(r"(\d+\.?\d*)%", line)
            if match and "benchmark" in line.lower():
                return float(match.group(1))

        # Fallback: look for any percentage
        for line in output.split("\n"):
            match = re.search(r"(\d+\.?\d*)%", line)
            if match:
                return float(match.group(1))

    except subprocess.TimeoutExpired:
        logger.error("Benchmark evaluation timed out")
    except Exception as e:
        logger.error(f"Benchmark evaluation failed: {e}")

    return None


def evaluate_checkpoint(
    checkpoint_path,
    base_model_name,
    processor,
    eval_samples,
    output_dir,
    benchmark_dir,
    max_new_tokens=64,
    min_pixels=128 * 28 * 28,
    max_pixels=256 * 28 * 28,
):
    """Evaluate a single checkpoint."""
    checkpoint_name = os.path.basename(checkpoint_path)
    logger.info(f"Evaluating {checkpoint_name}...")

    # Load base model (full precision for eval — no quantization)
    logger.info("Loading base model (bf16)...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )

    # Load LoRA adapter
    logger.info(f"Loading LoRA adapter from {checkpoint_path}...")
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model = model.merge_and_unload()
    model.eval()

    # Generate predictions
    predictions = generate_predictions(
        model, processor, eval_samples, max_new_tokens=max_new_tokens,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )

    # Save predictions CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{checkpoint_name}_predictions.csv")
    save_predictions_csv(predictions, csv_path)

    # Save detailed predictions JSON
    json_path = os.path.join(output_dir, f"{checkpoint_name}_predictions.json")
    with open(json_path, "w") as f:
        json.dump(predictions, f, indent=2)

    # Run official benchmark
    score = run_official_benchmark(csv_path, benchmark_dir)

    # Clean up model to free GPU memory
    del model
    torch.cuda.empty_cache()

    return {
        "checkpoint": checkpoint_name,
        "checkpoint_path": checkpoint_path,
        "official_score": score,
        "num_predictions": len(predictions),
        "predictions_csv": csv_path,
        "predictions_json": json_path,
    }


def find_checkpoints(checkpoint_dir):
    """Find all checkpoint-* directories, sorted by step number."""
    pattern = os.path.join(checkpoint_dir, "checkpoint-*")
    checkpoints = []
    for path in glob(pattern):
        if os.path.isdir(path):
            match = re.search(r"checkpoint-(\d+)", os.path.basename(path))
            if match:
                step = int(match.group(1))
                checkpoints.append((step, path))
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints


def parse_args():
    parser = argparse.ArgumentParser(description="VQA v3 Post-hoc Evaluation")
    parser.add_argument(
        "--checkpoint", default=None,
        help="Path to a single checkpoint to evaluate",
    )
    parser.add_argument(
        "--checkpoint_dir", default=None,
        help="Directory containing multiple checkpoint-* subdirs",
    )
    parser.add_argument(
        "--base_model", default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Base model name",
    )
    parser.add_argument(
        "--eval_parquet",
        default="data/raw/lingoqa/evaluation/val.parquet",
        help="Path to evaluation parquet file",
    )
    parser.add_argument(
        "--images_base",
        default="data/raw/lingoqa/evaluation/",
        help="Base path for evaluation images",
    )
    parser.add_argument(
        "--output_dir",
        default="results/metrics/vqa_v3",
        help="Output directory for results",
    )
    parser.add_argument(
        "--benchmark_dir",
        default="evaluation/lingoqa_benchmark",
        help="Path to official LingoQA benchmark code",
    )
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--min_pixels", type=int, default=128 * 28 * 28)  # 100,352
    parser.add_argument("--max_pixels", type=int, default=256 * 28 * 28)  # 200,704
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.checkpoint and not args.checkpoint_dir:
        logger.error("Must specify either --checkpoint or --checkpoint_dir")
        sys.exit(1)

    # Load processor with SAME resolution as training
    logger.info(f"Loading processor (min_pixels={args.min_pixels}, max_pixels={args.max_pixels})...")
    processor = AutoProcessor.from_pretrained(
        args.base_model,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    # Load evaluation data
    logger.info("Loading evaluation data...")
    eval_samples = load_eval_data(args.eval_parquet, args.images_base)

    # Determine checkpoints to evaluate
    if args.checkpoint:
        checkpoints = [(0, args.checkpoint)]
    else:
        checkpoints = find_checkpoints(args.checkpoint_dir)
        if not checkpoints:
            logger.error(f"No checkpoints found in {args.checkpoint_dir}")
            sys.exit(1)
        logger.info(f"Found {len(checkpoints)} checkpoints: {[s for s, _ in checkpoints]}")

    # Evaluate each checkpoint
    all_results = []
    for step, ckpt_path in checkpoints:
        result = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            base_model_name=args.base_model,
            processor=processor,
            eval_samples=eval_samples,
            output_dir=args.output_dir,
            benchmark_dir=args.benchmark_dir,
            max_new_tokens=args.max_new_tokens,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
        )
        result["step"] = step
        all_results.append(result)
        logger.info(
            f"  {result['checkpoint']}: "
            f"Official={result['official_score']}%"
        )

    # Save summary
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSummary saved to {summary_path}")

    # Print results table
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"{'Checkpoint':<20} {'Official Score':>15}")
    logger.info("-" * 40)
    best_score = 0
    best_ckpt = None
    for r in all_results:
        score_str = f"{r['official_score']:.1f}%" if r['official_score'] else "N/A"
        logger.info(f"{r['checkpoint']:<20} {score_str:>15}")
        if r['official_score'] and r['official_score'] > best_score:
            best_score = r['official_score']
            best_ckpt = r['checkpoint']

    if best_ckpt:
        logger.info(f"\nBest: {best_ckpt} with {best_score:.1f}%")


if __name__ == "__main__":
    main()
