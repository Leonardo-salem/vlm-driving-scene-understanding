#!/usr/bin/env python3
"""
Training orchestrator for Visual Grounding (Referring Object Detection).

Trains using LLaMA-Factory in segments, computing AP50 on the validation set
at each evaluation step. Implements early stopping based on AP50.

Primary metric: AP50 (percentage of predictions with IoU >= 0.5)
Dataset: Talk2Car (8.3K train, 1.2K val)
Task prefix: [GROUNDING]

Usage:
    # Fresh training run
    python scripts/train_with_eval_grounding.py \
        --config configs/experiments/qwen2.5-3b_grounding_qlora.yaml \
        --patience 5

    # Resume from last checkpoint
    python scripts/train_with_eval_grounding.py \
        --config configs/experiments/qwen2.5-3b_grounding_qlora.yaml \
        --patience 5 --resume
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import yaml


# ============================================================================
# AP50 metric computation
# ============================================================================

def parse_bbox_from_text(text):
    """Extract bounding box [x1, y1, x2, y2] from model output text.

    Supports formats:
        - bbox: (x1, y1), (x2, y2)   [our training format]
        - [x1, y1, x2, y2]
        - bbox: x1, y1, x2, y2
    """
    # Pattern 1: (x1, y1), (x2, y2) — our standard format
    match = re.search(r"\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)", text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    # Pattern 2: [x1, y1, x2, y2]
    match = re.search(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    # Pattern 3: bbox: x1, y1, x2, y2
    match = re.search(r"bbox[:\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)", text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    return None


def compute_iou(box1, box2):
    """Compute Intersection over Union between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap50(predictions_jsonl):
    """Compute AP50 and related grounding metrics from LLaMA-Factory prediction JSONL.

    Args:
        predictions_jsonl: Path to generated_predictions.jsonl
            Each line: {"label": "...", "predict": "..."}

    Returns:
        dict with AP50, AP50_95, mean_iou, parse stats
    """
    ious = []
    parse_failures = 0

    with open(predictions_jsonl) as f:
        for line in f:
            data = json.loads(line)
            pred_bbox = parse_bbox_from_text(data.get("predict", ""))
            gt_bbox = parse_bbox_from_text(data.get("label", ""))
            if pred_bbox is None or gt_bbox is None:
                parse_failures += 1
                ious.append(0.0)
            else:
                ious.append(compute_iou(pred_bbox, gt_bbox))

    ious = np.array(ious)
    n = len(ious)

    # AP at multiple IoU thresholds (Talk2Car protocol)
    thresholds = np.arange(0.5, 1.0, 0.05)
    ap_per_thresh = {f"AP{int(t*100)}": float(np.mean(ious >= t)) for t in thresholds} if n > 0 else {}
    ap50 = ap_per_thresh.get("AP50", 0.0)
    ap50_95 = float(np.mean(list(ap_per_thresh.values()))) if ap_per_thresh else 0.0
    mean_iou = float(np.mean(ious)) if n > 0 else 0.0

    return {
        "AP50": ap50,
        "AP50_95": ap50_95,
        "mean_iou": mean_iou,
        "parse_failures": parse_failures,
        "parse_success_rate": (n - parse_failures) / n if n > 0 else 0,
        "total_samples": n,
        **ap_per_thresh,
    }


# ============================================================================
# LLaMA-Factory helpers
# ============================================================================

def compute_total_steps(config):
    """Calculate total training steps from config and dataset size."""
    dataset_dir = config.get("dataset_dir", "data")
    dataset_name = config.get("dataset", "")

    with open(os.path.join(dataset_dir, "dataset_info.json")) as f:
        info = json.load(f)

    if dataset_name not in info:
        return None

    data_path = os.path.join(dataset_dir, info[dataset_name]["file_name"])
    with open(data_path) as f:
        n_samples = len(json.load(f))

    batch = config.get("per_device_train_batch_size", 1)
    accum = config.get("gradient_accumulation_steps", 1)
    epochs = config.get("num_train_epochs", 3)
    return math.ceil(n_samples / (batch * accum)) * epochs


def write_temp_config(base_config, overrides, path):
    """Write a YAML config with overrides applied."""
    merged = {**base_config, **overrides}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(merged, f, default_flow_style=False)


def run_training_segment(config, target_step, output_dir, resume_from=None):
    """Train up to target_step using LLaMA-Factory."""
    overrides = {"max_steps": target_step, "eval_strategy": "no"}
    if resume_from:
        overrides["resume_from_checkpoint"] = resume_from

    temp_path = os.path.join(output_dir, "_temp_configs", f"train_to_{target_step}.yaml")
    write_temp_config(config, overrides, temp_path)

    print(f"\n{'='*60}")
    print(f"TRAIN | target_step={target_step} | resume={'yes' if resume_from else 'no'}")
    print(f"{'='*60}")

    result = subprocess.run(["llamafactory-cli", "train", temp_path])
    return result.returncode == 0


def run_inference(config, checkpoint_path, output_dir, step):
    """Generate predictions on the validation set using a checkpoint."""
    pred_config = {
        "stage": "sft",
        "do_predict": True,
        "predict_with_generate": True,
        "model_name_or_path": config["model_name_or_path"],
        "adapter_name_or_path": checkpoint_path,
        "template": config["template"],
        "finetuning_type": "lora",
        "dataset_dir": config.get("dataset_dir", "data"),
        "eval_dataset": config.get("eval_dataset", ""),
        "cutoff_len": config.get("cutoff_len", 2048),
        "max_new_tokens": 128,
        "preprocessing_num_workers": config.get("preprocessing_num_workers", 8),
        "output_dir": output_dir,
        "overwrite_output_dir": True,
        "per_device_eval_batch_size": config.get("per_device_eval_batch_size", 4),
        "bf16": True,
        "flash_attn": "auto",
    }
    if "quantization_bit" in config:
        pred_config["quantization_bit"] = config["quantization_bit"]
        pred_config["quantization_method"] = config.get("quantization_method", "bitsandbytes")

    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, "predict_config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(pred_config, f, default_flow_style=False)

    print(f"\n{'='*60}")
    print(f"INFERENCE | step={step} | val_set={config.get('eval_dataset', '')}")
    print(f"{'='*60}")

    result = subprocess.run(["llamafactory-cli", "train", config_path])
    pred_file = os.path.join(output_dir, "generated_predictions.jsonl")
    if result.returncode == 0 and os.path.exists(pred_file):
        return pred_file
    print(f"ERROR: Inference failed at step {step}")
    return None


# ============================================================================
# Main orchestrator
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train visual grounding model with AP50 evaluation at each checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="LLaMA-Factory experiment YAML")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience (default: 5 evals without AP50 improvement)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint, skip already-evaluated steps")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    eval_steps = config.get("eval_steps", 200)
    output_dir = config["output_dir"]
    config["save_steps"] = eval_steps  # ensure checkpoints align with eval

    total_steps = compute_total_steps(config)
    if total_steps is None:
        print("ERROR: Could not determine total steps"); sys.exit(1)

    print(f"\n{'#'*60}")
    print(f"# Visual Grounding Training with AP50 Evaluation")
    print(f"{'#'*60}")
    print(f"Config:      {args.config}")
    print(f"Model:       {config['model_name_or_path']}")
    print(f"Total steps: {total_steps}")
    print(f"Eval every:  {eval_steps} steps")
    print(f"Patience:    {args.patience} evals")
    print(f"Output:      {output_dir}")
    print(f"{'#'*60}\n")

    # --- State ---
    metrics_log = []
    metrics_path = os.path.join(output_dir, "task_metrics_log.json")
    best_ap50 = 0.0
    best_step = 0
    no_improve = 0
    start_step = 0

    # Resume
    if args.resume and os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics_log = json.load(f)
        if metrics_log:
            start_step = metrics_log[-1]["step"]
            best_entry = max(metrics_log, key=lambda x: x["AP50"])
            best_ap50 = best_entry["AP50"]
            best_step = best_entry["step"]
            print(f"Resuming from step {start_step}, best AP50={best_ap50:.4f} @ step {best_step}\n")

    # Build eval schedule
    eval_points = sorted(set(
        list(range(eval_steps, total_steps + 1, eval_steps)) +
        ([total_steps] if total_steps % eval_steps != 0 else [])
    ))
    eval_points = [s for s in eval_points if s > start_step]
    current_step = start_step

    for target_step in eval_points:
        # Resume checkpoint
        resume_ckpt = None
        if current_step > 0:
            ckpt = os.path.join(output_dir, f"checkpoint-{current_step}")
            if os.path.exists(ckpt):
                resume_ckpt = ckpt

        # === TRAIN ===
        t0 = time.time()
        ok = run_training_segment(config, target_step, output_dir, resume_ckpt)
        train_min = (time.time() - t0) / 60
        if not ok:
            print(f"\nERROR: Training failed at step {target_step}"); break

        # Find checkpoint
        ckpt = os.path.join(output_dir, f"checkpoint-{target_step}")
        if not os.path.exists(ckpt):
            # Find closest
            for d in sorted(os.listdir(output_dir), reverse=True):
                if d.startswith("checkpoint-"):
                    ckpt = os.path.join(output_dir, d)
                    target_step = int(d.split("-")[1])
                    break

        # === INFERENCE ===
        pred_dir = os.path.join(output_dir, f"predictions_step{target_step}")
        t0 = time.time()
        pred_file = run_inference(config, ckpt, pred_dir, target_step)
        pred_min = (time.time() - t0) / 60
        if pred_file is None:
            current_step = target_step; continue

        # === EVALUATE ===
        metrics = compute_ap50(pred_file)
        metrics["step"] = target_step
        metrics["train_min"] = round(train_min, 1)
        metrics["pred_min"] = round(pred_min, 1)
        metrics_log.append(metrics)

        os.makedirs(output_dir, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(metrics_log, f, indent=2)

        # === PRINT ===
        ap50 = metrics["AP50"]
        print(f"\n{'='*60}")
        print(f"Step {target_step}/{total_steps} | AP50: {ap50:.4f} | mAP: {metrics['AP50_95']:.4f} | IoU: {metrics['mean_iou']:.4f}")
        print(f"Parse: {metrics['parse_success_rate']:.1%} ({metrics['parse_failures']} failures / {metrics['total_samples']} total)")
        print(f"Time: train={train_min:.1f}min | inference={pred_min:.1f}min")

        # === EARLY STOPPING ===
        if ap50 > best_ap50:
            delta = ap50 - best_ap50
            best_ap50 = ap50
            best_step = target_step
            no_improve = 0
            print(f">>> New best AP50! (+{delta:.4f})")
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{args.patience})")

        print(f"Best: AP50={best_ap50:.4f} @ step {best_step}")
        print(f"{'='*60}")

        if no_improve >= args.patience:
            print(f"\n*** EARLY STOPPING at step {target_step} ***")
            print(f"Best AP50: {best_ap50:.4f} @ step {best_step}")
            break

        current_step = target_step

    # === SUMMARY ===
    print(f"\n{'#'*60}")
    print(f"# TRAINING COMPLETE")
    print(f"{'#'*60}")
    if metrics_log:
        print(f"Best AP50: {best_ap50:.4f} @ step {best_step}")
        print(f"Checkpoint: {os.path.join(output_dir, f'checkpoint-{best_step}')}")
        print(f"\nStep  | AP50   | mAP    | IoU    | Parse")
        print(f"------+--------+--------+--------+------")
        for m in metrics_log:
            print(f"{m['step']:5d} | {m['AP50']:.4f} | {m['AP50_95']:.4f} | {m['mean_iou']:.4f} | {m['parse_success_rate']:.1%}")
    print(f"\nMetrics: {metrics_path}")


if __name__ == "__main__":
    main()
