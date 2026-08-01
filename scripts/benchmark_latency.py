#!/usr/bin/env python3
"""Benchmark inference latency for Qwen3-VL-2B single-task checkpoints.

Measures per-sample inference latency (model.generate() only) for each
downstream task: grounding, VQA, and trajectory prediction.

Uses 20 samples per task with 3 warmup iterations (not counted).
Reports mean, std, min, max latency in seconds.

Example:
    python scripts/benchmark_latency.py \
        --tasks grounding vqa trajectory \
        --num_samples 20 --warmup 3
"""

import argparse
import importlib
import json
import logging
import os
import sys
import time

import numpy as np
import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT = "."

# ─── Task Configs ────────────────────────────────────────────────────────

TASK_CONFIGS = {
    "grounding": {
        "checkpoint": "results/checkpoints/qwen3-2b_grounding_qlora/checkpoint-800",
        "data_path": "data/processed/grounding_test.json",
        "max_new_tokens": 64,
        "input_type": "image",
        "system_prompt": None,
    },
    "vqa": {
        "checkpoint": "results/checkpoints/qwen3-2b-vqa/checkpoint-100",
        "data_path": "data/processed/vqa_val.json",
        "max_new_tokens": 64,
        "input_type": "video",
        "system_prompt": (
            "You are a helpful driving assistant. Answer the question based on the "
            "video frames from the vehicle's front camera."
        ),
    },
    "trajectory": {
        "checkpoint": "results/checkpoints/qwen3-2b-trajectory/checkpoint-1500",
        "data_path": "data/processed/trajectory_val.json",
        "max_new_tokens": 256,
        "input_type": "image",
        "system_prompt": None,
    },
}

MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_CLASS_NAME = "Qwen3VLForConditionalGeneration"


# ─── Model Loading ──────────────────────────────────────────────────────

def load_model(checkpoint_path, use_quantized=True):
    """Load base model + LoRA adapter."""
    model_cls = getattr(importlib.import_module("transformers"), MODEL_CLASS_NAME)

    if use_quantized:
        logger.info(f"Loading {MODEL_NAME} (4-bit QLoRA)...")
        model = model_cls.from_pretrained(
            MODEL_NAME,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            ),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )
        model = PeftModel.from_pretrained(model, checkpoint_path)
    else:
        logger.info(f"Loading {MODEL_NAME} (bf16 + merge)...")
        model = model_cls.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )
        model = PeftModel.from_pretrained(model, checkpoint_path)
        model = model.merge_and_unload()

    model.eval()
    return model


# ─── Data Loading ────────────────────────────────────────────────────────

def load_samples(data_path, num_samples, images_base="data/"):
    """Load samples from JSON dataset."""
    full_path = os.path.join(PROJECT, data_path)
    with open(full_path) as f:
        data = json.load(f)

    data = data[:num_samples]

    samples = []
    for item in data:
        convs = item["conversations"]
        human_text = convs[0]["value"].replace("<image>", "").replace("<image>\n", "").strip()
        gt_text = convs[1]["value"]
        image_paths = [os.path.join(PROJECT, images_base, p) for p in item["images"]]

        samples.append({
            "human_text": human_text,
            "gt_text": gt_text,
            "image_paths": image_paths,
        })

    return samples


# ─── Inference with Timing ───────────────────────────────────────────────

def build_messages(sample, task_config):
    """Build chat messages for a sample based on task type."""
    messages = []

    if task_config["system_prompt"]:
        messages.append({
            "role": "system",
            "content": [{"type": "text", "text": task_config["system_prompt"]}],
        })

    user_content = []
    if task_config["input_type"] == "video":
        user_content.append({
            "type": "video",
            "video": sample["image_paths"],
            "fps": 1.0,
            "min_pixels": 200704,
            "max_pixels": 401408,
        })
    else:
        user_content.append({
            "type": "image",
            "image": f"file://{sample['image_paths'][0]}",
            "min_pixels": 200704,
            "max_pixels": 401408,
        })

    user_content.append({"type": "text", "text": sample["human_text"]})
    messages.append({"role": "user", "content": user_content})

    return messages


def run_single_inference(model, processor, sample, task_config):
    """Run a single inference and return the latency in seconds.

    Timing covers: tokenization + model.generate() + decoding.
    This represents the full end-to-end per-sample inference time.
    """
    messages = build_messages(sample, task_config)

    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )

    if task_config["input_type"] == "video":
        img_inputs, vid_inputs = None, process_vision_info(messages)[1]
    else:
        img_inputs, vid_inputs = process_vision_info(messages)[0], None

    # --- Start timing ---
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    inputs = processor(
        text=[text],
        images=img_inputs or None,
        videos=vid_inputs or None,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=task_config["max_new_tokens"],
            do_sample=False,
        )

    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    answer = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    # --- End timing ---

    latency = t_end - t_start
    num_tokens = len(generated_ids)

    return latency, num_tokens, answer


# ─── Benchmark Runner ────────────────────────────────────────────────────

def benchmark_task(model, processor, task_name, task_config, num_samples, warmup):
    """Benchmark a single task and return latency stats."""
    total_needed = num_samples + warmup
    samples = load_samples(task_config["data_path"], total_needed)

    if len(samples) < total_needed:
        logger.warning(
            f"Only {len(samples)} samples available, need {total_needed}. "
            f"Adjusting."
        )
        warmup = min(warmup, max(0, len(samples) - num_samples))
        samples = samples[: num_samples + warmup]

    logger.info(f"\n{'='*55}")
    logger.info(f"  Benchmarking: {task_name.upper()}")
    logger.info(f"  Checkpoint: {task_config['checkpoint']}")
    logger.info(f"  Warmup: {warmup} | Measured: {num_samples}")
    logger.info(f"{'='*55}")

    latencies = []
    token_counts = []

    for i, sample in enumerate(samples):
        is_warmup = i < warmup
        latency, num_tokens, answer = run_single_inference(
            model, processor, sample, task_config
        )

        if is_warmup:
            logger.info(f"  [warmup {i+1}/{warmup}] {latency:.3f}s ({num_tokens} tokens)")
        else:
            latencies.append(latency)
            token_counts.append(num_tokens)
            idx = i - warmup + 1
            if idx <= 3 or idx == num_samples:
                logger.info(
                    f"  [sample {idx}/{num_samples}] {latency:.3f}s "
                    f"({num_tokens} tokens)"
                )

    latencies = np.array(latencies)
    token_counts = np.array(token_counts)

    stats = {
        "task": task_name,
        "checkpoint": task_config["checkpoint"],
        "num_samples": len(latencies),
        "warmup": warmup,
        "latency_mean_s": float(np.mean(latencies)),
        "latency_std_s": float(np.std(latencies)),
        "latency_min_s": float(np.min(latencies)),
        "latency_max_s": float(np.max(latencies)),
        "latency_median_s": float(np.median(latencies)),
        "tokens_mean": float(np.mean(token_counts)),
        "tokens_std": float(np.std(token_counts)),
    }

    logger.info(f"\n  Results for {task_name.upper()}:")
    logger.info(f"  Mean latency:   {stats['latency_mean_s']:.3f}s +/- {stats['latency_std_s']:.3f}s")
    logger.info(f"  Median latency: {stats['latency_median_s']:.3f}s")
    logger.info(f"  Min / Max:      {stats['latency_min_s']:.3f}s / {stats['latency_max_s']:.3f}s")
    logger.info(f"  Avg tokens:     {stats['tokens_mean']:.1f} +/- {stats['tokens_std']:.1f}")

    return stats


# ─── Main ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark inference latency for Qwen3-VL-2B",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tasks", nargs="+",
                    default=["grounding", "vqa", "trajectory"],
                    choices=["grounding", "vqa", "trajectory"],
                    help="Tasks to benchmark")
    p.add_argument("--num_samples", type=int, default=20,
                    help="Number of samples to measure (excluding warmup)")
    p.add_argument("--warmup", type=int, default=3,
                    help="Number of warmup iterations (not counted)")
    p.add_argument("--output_dir", default="results/metrics/latency",
                    help="Directory to save results")
    p.add_argument("--quantized", action="store_true", default=True,
                    help="Use 4-bit QLoRA (matches training)")
    p.add_argument("--no-quantized", dest="quantized", action="store_false",
                    help="Use bf16 + merge (no quantization)")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = os.path.join(PROJECT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=200704, max_pixels=401408,
    )

    all_results = []
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0

    for task_name in args.tasks:
        task_config = TASK_CONFIGS[task_name]
        checkpoint_path = os.path.join(PROJECT, task_config["checkpoint"])

        logger.info(f"\nLoading model for {task_name}...")
        model = load_model(checkpoint_path, use_quantized=args.quantized)

        stats = benchmark_task(
            model, processor, task_name, task_config,
            args.num_samples, args.warmup,
        )
        stats["gpu"] = gpu_name
        stats["gpu_memory_gb"] = f"{gpu_mem:.1f}"
        stats["model"] = MODEL_NAME
        stats["quantization"] = "4-bit NF4" if args.quantized else "bf16"
        all_results.append(stats)

        del model
        torch.cuda.empty_cache()

    # Save results
    results_path = os.path.join(output_dir, "qwen3-2b_latency.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved to {results_path}")

    # Print summary table
    print("\n" + "=" * 70)
    print("  LATENCY BENCHMARK SUMMARY — Qwen3-VL-2B-Instruct")
    print(f"  GPU: {gpu_name} ({gpu_mem:.0f} GB)")
    print(f"  Quantization: {'4-bit NF4 (QLoRA)' if args.quantized else 'bf16 (merged)'}")
    print(f"  Samples per task: {args.num_samples} (+ {args.warmup} warmup)")
    print("=" * 70)
    print(f"  {'Task':<15} {'Mean (s)':<12} {'Std (s)':<10} {'Median (s)':<12} {'Tokens':<10}")
    print("-" * 70)
    for r in all_results:
        print(
            f"  {r['task']:<15} {r['latency_mean_s']:<12.3f} "
            f"{r['latency_std_s']:<10.3f} {r['latency_median_s']:<12.3f} "
            f"{r['tokens_mean']:<10.1f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
