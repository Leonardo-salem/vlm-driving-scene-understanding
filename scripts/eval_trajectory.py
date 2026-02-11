#!/usr/bin/env python3
"""Evaluate trajectory checkpoints: generate predictions and compute ADE/FDE.

Loads base model + LoRA adapter, generates trajectory predictions for each
validation sample, then computes ADE/FDE metrics.

Example:
    python scripts/eval_trajectory.py \
        --model_family qwen2.5-vl \
        --model_name Qwen/Qwen2.5-VL-3B-Instruct \
        --checkpoint results/checkpoints/qwen2.5-3b-trajectory/checkpoint-1500 \
        --val_json data/processed/trajectory_val.json \
        --images_base data/ \
        --output_dir results/metrics/trajectory
"""

import argparse
import importlib
import json
import logging
import math
import os
import re
import sys
from glob import glob

import numpy as np
import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "qwen3-vl": {
        "class_name": "Qwen3VLForConditionalGeneration",
    },
    "qwen2.5-vl": {
        "class_name": "Qwen2_5_VLForConditionalGeneration",
    },
}


# ─── Trajectory Parsing & Metrics ────────────────────────────────────────

def parse_waypoints_from_text(text):
    """Extract trajectory waypoints from model output text.

    Supports formats:
        - t=0.5s: (x, y)
        - (x, y), (x, y), ...
        - [(x, y), (x, y), ...]
        - [x, y], [x, y], ...
    """
    # Pattern 1: t=X.Xs: (x, y) format (our standard format)
    matches = re.findall(r"t=[\d.]+s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)", text)
    if matches:
        return [(float(x), float(y)) for x, y in matches]

    # Pattern 2: (x, y) pairs — at least 2 needed
    matches = re.findall(r"\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)", text)
    if len(matches) >= 2:
        return [(float(x), float(y)) for x, y in matches]

    # Pattern 3: [x, y] pairs
    matches = re.findall(r"\[([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\]", text)
    if len(matches) >= 2:
        return [(float(x), float(y)) for x, y in matches]

    return None


def compute_ade(pred, gt):
    """Average Displacement Error across all matched waypoints."""
    n = min(len(pred), len(gt))
    if n == 0:
        return float("inf")
    total = sum(math.sqrt((pred[i][0] - gt[i][0])**2 + (pred[i][1] - gt[i][1])**2)
                for i in range(n))
    return total / n


def compute_fde(pred, gt):
    """Final Displacement Error at last matched waypoint."""
    n = min(len(pred), len(gt))
    if n == 0:
        return float("inf")
    dx = pred[n-1][0] - gt[n-1][0]
    dy = pred[n-1][1] - gt[n-1][1]
    return math.sqrt(dx**2 + dy**2)


def compute_ade_at_horizon(pred, gt, horizon_idx):
    """ADE up to a specific waypoint index (e.g., 2 for 1s, 4 for 2s, 6 for 3s)."""
    n = min(len(pred), len(gt), horizon_idx)
    if n == 0:
        return float("inf")
    total = sum(math.sqrt((pred[i][0] - gt[i][0])**2 + (pred[i][1] - gt[i][1])**2)
                for i in range(n))
    return total / n


def constant_velocity_baseline(speed, dt=0.5, n_points=6):
    """Predict trajectory assuming constant speed, straight ahead."""
    return [(speed * dt * (i + 1), 0.0) for i in range(n_points)]


def extract_speed_from_prompt(text):
    """Extract speed from the user prompt text. Handles negative zero (-0.0)."""
    match = re.search(r"Speed:\s*([-+]?\d*\.?\d+)\s*m/s", text)
    if match:
        return float(match.group(1))
    return 0.0


# ─── Data Loading ────────────────────────────────────────────────────────

def load_eval_data(val_json, images_base):
    """Load validation samples from trajectory JSON."""
    with open(val_json) as f:
        data = json.load(f)

    samples = []
    for item in data:
        convs = item["conversations"]
        human_text = convs[0]["value"]
        gt_text = convs[1]["value"]
        image_rel = item["images"][0]
        image_path = os.path.join(images_base, image_rel)

        samples.append({
            "id": item.get("id", ""),
            "human_text": human_text,
            "gt_text": gt_text,
            "image_path": image_path,
        })

    logger.info(f"Loaded {len(samples)} eval samples from {val_json}")
    return samples


# ─── Prediction Generation ───────────────────────────────────────────────

def generate_predictions(model, processor, samples, min_pixels, max_pixels,
                         max_new_tokens=512, batch_size=1):
    """Generate trajectory predictions for all samples."""
    predictions = []
    for sample in tqdm(samples, desc="Predicting"):
        text_only = sample["human_text"].replace("<image>\n", "")

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": f"file://{sample['image_path']}",
                 "min_pixels": min_pixels, "max_pixels": max_pixels},
                {"type": "text", "text": text_only},
            ]},
        ]

        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        img_inputs, _ = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=img_inputs or None,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        answer = processor.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        predictions.append({
            "id": sample["id"],
            "prediction": answer,
            "ground_truth": sample["gt_text"],
            "human_text": sample["human_text"],
        })

    return predictions


# ─── Evaluation ──────────────────────────────────────────────────────────

def evaluate_predictions(predictions):
    """Compute ADE/FDE metrics from prediction list."""
    all_ade = []
    all_fde = []
    all_ade_1s = []
    all_ade_2s = []
    all_ade_3s = []
    parse_ok = 0
    parse_fail = 0
    cv_ade_list = []
    cv_fde_list = []

    for pred in predictions:
        pred_wp = parse_waypoints_from_text(pred["prediction"])
        gt_wp = parse_waypoints_from_text(pred["ground_truth"])

        if pred_wp is None or gt_wp is None:
            parse_fail += 1
            continue

        parse_ok += 1
        ade = compute_ade(pred_wp, gt_wp)
        fde = compute_fde(pred_wp, gt_wp)
        all_ade.append(ade)
        all_fde.append(fde)

        # Horizon-specific ADE (2 waypoints = 1s, 4 = 2s, 6 = 3s)
        all_ade_1s.append(compute_ade_at_horizon(pred_wp, gt_wp, 2))
        all_ade_2s.append(compute_ade_at_horizon(pred_wp, gt_wp, 4))
        all_ade_3s.append(compute_ade_at_horizon(pred_wp, gt_wp, 6))

        # Constant velocity baseline
        speed = extract_speed_from_prompt(pred["human_text"])
        cv_wp = constant_velocity_baseline(speed)
        cv_ade_list.append(compute_ade(cv_wp, gt_wp))
        cv_fde_list.append(compute_fde(cv_wp, gt_wp))

    n_total = len(predictions)
    metrics = {
        "total_samples": n_total,
        "parse_success": parse_ok,
        "parse_failures": parse_fail,
        "parse_rate": parse_ok / n_total if n_total > 0 else 0,
        "ADE": float(np.mean(all_ade)) if all_ade else float("inf"),
        "FDE": float(np.mean(all_fde)) if all_fde else float("inf"),
        "ADE_1s": float(np.mean(all_ade_1s)) if all_ade_1s else float("inf"),
        "ADE_2s": float(np.mean(all_ade_2s)) if all_ade_2s else float("inf"),
        "ADE_3s": float(np.mean(all_ade_3s)) if all_ade_3s else float("inf"),
        "ADE_std": float(np.std(all_ade)) if all_ade else 0,
        "FDE_std": float(np.std(all_fde)) if all_fde else 0,
        "CV_ADE": float(np.mean(cv_ade_list)) if cv_ade_list else float("inf"),
        "CV_FDE": float(np.mean(cv_fde_list)) if cv_fde_list else float("inf"),
    }
    return metrics


def print_metrics(metrics, checkpoint_name=""):
    """Pretty-print evaluation metrics."""
    logger.info(f"\n{'='*55}")
    logger.info(f"  Trajectory Evaluation: {checkpoint_name}")
    logger.info(f"{'='*55}")
    logger.info(f"  Samples:       {metrics['total_samples']}")
    logger.info(f"  Parse rate:    {metrics['parse_rate']:.1%} ({metrics['parse_success']}/{metrics['total_samples']})")
    logger.info(f"  ADE (overall): {metrics['ADE']:.4f} m  (std: {metrics['ADE_std']:.4f})")
    logger.info(f"  ADE @ 1s:      {metrics['ADE_1s']:.4f} m")
    logger.info(f"  ADE @ 2s:      {metrics['ADE_2s']:.4f} m")
    logger.info(f"  ADE @ 3s:      {metrics['ADE_3s']:.4f} m")
    logger.info(f"  FDE @ 3s:      {metrics['FDE']:.4f} m  (std: {metrics['FDE_std']:.4f})")
    logger.info(f"  ---")
    logger.info(f"  Const. vel. baseline ADE: {metrics['CV_ADE']:.4f} m")
    logger.info(f"  Const. vel. baseline FDE: {metrics['CV_FDE']:.4f} m")
    logger.info(f"{'='*55}")


# ─── Checkpoint Management ───────────────────────────────────────────────

def find_checkpoints(checkpoint_dir):
    """Find checkpoint-* directories sorted by step number."""
    checkpoints = []
    for path in glob(os.path.join(checkpoint_dir, "checkpoint-*")):
        if os.path.isdir(path):
            match = re.search(r"checkpoint-(\d+)", os.path.basename(path))
            if match:
                checkpoints.append((int(match.group(1)), path))
    return sorted(checkpoints)


def evaluate_checkpoint(checkpoint_path, model_cls, model_name, processor,
                        eval_samples, output_dir, min_pixels, max_pixels,
                        max_samples=0):
    """Run full evaluation pipeline for one checkpoint."""
    name = os.path.basename(checkpoint_path)
    logger.info(f"Evaluating {name}...")

    # Load with SAME 4-bit quantization as training (critical for LoRA compatibility)
    model = model_cls.from_pretrained(
        model_name,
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
    # Keep LoRA adapter attached (cannot merge into quantized weights)
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()

    samples = eval_samples
    if max_samples > 0:
        samples = samples[:max_samples]

    predictions = generate_predictions(
        model, processor, samples, min_pixels, max_pixels
    )

    # Save predictions
    os.makedirs(output_dir, exist_ok=True)
    pred_path = os.path.join(output_dir, f"{name}_predictions.json")
    with open(pred_path, "w") as f:
        json.dump(predictions, f, indent=2)
    logger.info(f"Saved predictions to {pred_path}")

    # Compute metrics
    metrics = evaluate_predictions(predictions)
    metrics["checkpoint"] = name
    print_metrics(metrics, name)

    # Save metrics
    metrics_path = os.path.join(output_dir, f"{name}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    del model
    torch.cuda.empty_cache()
    return metrics


# ─── Main ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate trajectory prediction checkpoints",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_family", default="qwen2.5-vl",
                    choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--checkpoint", default=None,
                    help="Single checkpoint path")
    p.add_argument("--checkpoint_dir", default=None,
                    help="Directory with checkpoint-* subdirs")
    p.add_argument("--val_json", required=True,
                    help="Path to trajectory_val.json")
    p.add_argument("--images_base", default="data/",
                    help="Base directory for image paths")
    p.add_argument("--output_dir", default="results/metrics/trajectory")
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=401408)
    p.add_argument("--max_samples", type=int, default=0,
                    help="Limit eval samples (0 = all)")
    p.add_argument("--base_model", action="store_true",
                    help="Evaluate base model (zero-shot, no LoRA)")
    return p.parse_args()


def evaluate_base_model(model_cls, model_name, processor, eval_samples,
                        output_dir, min_pixels, max_pixels, max_samples=0):
    """Evaluate base model without any LoRA adapter (zero-shot)."""
    logger.info("Evaluating base model (zero-shot)...")

    model = model_cls.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()

    samples = eval_samples
    if max_samples > 0:
        samples = samples[:max_samples]

    predictions = generate_predictions(
        model, processor, samples, min_pixels, max_pixels
    )

    os.makedirs(output_dir, exist_ok=True)
    pred_path = os.path.join(output_dir, "base_model_predictions.json")
    with open(pred_path, "w") as f:
        json.dump(predictions, f, indent=2)
    logger.info(f"Saved predictions to {pred_path}")

    metrics = evaluate_predictions(predictions)
    metrics["checkpoint"] = "base_model"
    print_metrics(metrics, "base_model (zero-shot)")

    metrics_path = os.path.join(output_dir, "base_model_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    del model
    torch.cuda.empty_cache()
    return metrics


def main():
    args = parse_args()
    if not args.checkpoint and not args.checkpoint_dir and not args.base_model:
        logger.error("Specify --checkpoint, --checkpoint_dir, or --base_model")
        sys.exit(1)

    reg = MODEL_REGISTRY[args.model_family]
    model_cls = getattr(importlib.import_module("transformers"), reg["class_name"])

    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    eval_samples = load_eval_data(args.val_json, args.images_base)

    if args.base_model:
        m = evaluate_base_model(
            model_cls, args.model_name, processor,
            eval_samples, args.output_dir,
            args.min_pixels, args.max_pixels,
            args.max_samples,
        )
        m["step"] = 0
        summary_path = os.path.join(args.output_dir, "base_model_summary.json")
        with open(summary_path, "w") as f:
            json.dump([m], f, indent=2)
        return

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
        m = evaluate_checkpoint(
            path, model_cls, args.model_name, processor,
            eval_samples, args.output_dir,
            args.min_pixels, args.max_pixels,
            args.max_samples,
        )
        m["step"] = step
        results.append(m)

    # Summary
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n{'='*55}")
    logger.info("SUMMARY")
    logger.info(f"{'='*55}")
    for r in results:
        logger.info(f"  {r['checkpoint']}: ADE={r['ADE']:.4f}m  FDE={r['FDE']:.4f}m  parse={r['parse_rate']:.0%}")
    logger.info(f"  Const. velocity baseline: ADE={results[0]['CV_ADE']:.4f}m  FDE={results[0]['CV_FDE']:.4f}m")

    best = min(results, key=lambda r: r["ADE"])
    logger.info(f"\nBest: {best['checkpoint']} (ADE={best['ADE']:.4f}m)")


if __name__ == "__main__":
    main()
