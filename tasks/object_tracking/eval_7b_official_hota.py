#!/usr/bin/env python3
"""
Evaluation script for Qwen2.5-VL-7B with OFFICIAL HOTA implementation.

This script uses the corrected HOTA calculation that matches TrackEval,
the official evaluation tool used by TempRMOT baseline.

Identical to eval_3b_official_hota.py except for model size.

Usage:
    # Evaluate on FULL test set (862 samples - DEFAULT, same as TempRMOT official)
    python eval_7b_official_hota.py --checkpoint /path/to/checkpoint --num_frames 8

    # Quick evaluation on subset (for debugging)
    python eval_7b_official_hota.py --checkpoint /path/to/checkpoint --num_frames 8 --num_samples 50

Note: By default, evaluates on the FULL test set (862 samples) for fair comparison
with TempRMOT baseline. Use --num_samples for quick testing during development.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
import random
import numpy as np
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
from peft import PeftModel
from tqdm import tqdm

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset_3b import ReferKITTIDataset3B
from tasks.object_tracking.utils_3b import (
    extract_tracks_from_output,
    compute_tracking_iou,
    calculate_hota_metrics_official,
    calculate_hota_multi_alpha
)


def set_seed(seed=42):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_7b_checkpoint(checkpoint_path: str):
    """Load 7B model from checkpoint with optimizations for fast inference"""
    print(f"Loading 7B checkpoint from {checkpoint_path}")

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

    processor = Qwen2_5_VLProcessor.from_pretrained(
        model_id,
        trust_remote_code=True
    )

    # Load base model with optimizations:
    # - bfloat16: faster than 4-bit (no dequantization overhead)
    # - flash_attention_2: ~1.3-1.5x faster attention computation
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        attn_implementation="flash_attention_2"
    )

    # Load LoRA weights
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()

    # torch.compile() for ~1.2-1.4x faster inference
    print("Compiling model with torch.compile()...")
    model = torch.compile(model)

    return model, processor


def evaluate_tracking(
    model,
    processor,
    dataset,
    num_samples: int = 50,
    verbose: bool = True
):
    """
    Evaluate tracking with OFFICIAL HOTA metrics.
    Identical to 3B evaluation.
    """
    all_predictions = []
    all_ground_truths = []
    all_ious = []
    successful_tracks = 0

    num_samples = min(num_samples, len(dataset))
    print(f"\nEvaluating on {num_samples} samples with {dataset.num_frames} frames...")
    print(f"Using OFFICIAL HOTA implementation (frame-by-frame matching)")
    print(f"(TempRMOT baseline uses 8 frames for testing)")

    for idx in tqdm(range(num_samples), desc="Evaluating"):
        sample = dataset[idx]

        if verbose and idx < 5:
            print(f"\n{'='*60}")
            print(f"Sample {idx+1}/{num_samples}")
            print(f"Expression: {sample['expression']}")
            print(f"Total objects: {sample.get('total_objects', 0)}")
            print(f"Target objects: {sample.get('target_objects', 0)}")

        # Prepare input (remove assistant response to make model generate)
        messages = sample['messages'][:-1]
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = processor(
            text=[text],
            images=sample['images'],
            return_tensors="pt"
        ).to(model.device)

        # Generate with deterministic settings
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=4096,  # Same as 3B eval
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )

        # Decode
        generated_text = processor.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        if verbose and idx < 5:
            print(f"Generated output:\n{generated_text[:300]}...")

        # Extract tracks
        pred_tracks = extract_tracks_from_output(generated_text)
        gt_tracks = sample.get('gt_tracks', [])

        # Store for HOTA calculation
        all_predictions.append(pred_tracks)
        all_ground_truths.append(gt_tracks)

        # Compute IoU for legacy metric
        if pred_tracks and gt_tracks:
            iou = compute_tracking_iou(pred_tracks, gt_tracks)
            all_ious.append(iou)
            if iou > 0.5:
                successful_tracks += 1
        else:
            all_ious.append(0.0)

        # Print debug info for first few samples
        if verbose and idx < 5:
            print(f"Predicted tracks: {len(pred_tracks)}")
            print(f"GT tracks: {len(gt_tracks)}")
            if pred_tracks:
                pred_det_count = sum(len(frames) for frames in pred_tracks.values())
                print(f"Predicted detections (frames): {pred_det_count}")
            if gt_tracks:
                gt_det_count = sum(len(t['trajectory']) for t in gt_tracks)
                print(f"GT detections (frames): {gt_det_count}")

    # Calculate OFFICIAL HOTA metrics (single alpha=0.5)
    print("\nCalculating OFFICIAL HOTA metrics (alpha=0.5)...")
    hota_metrics_05 = calculate_hota_metrics_official(all_predictions, all_ground_truths, alpha=0.5)

    # Calculate multi-alpha HOTA (averaged like official TrackEval)
    print("Calculating multi-alpha HOTA metrics...")
    hota_metrics_multi = calculate_hota_multi_alpha(all_predictions, all_ground_truths)

    # Compute final metrics
    metrics = {
        # Official HOTA at alpha=0.5
        'hota': hota_metrics_05['HOTA'],
        'deta': hota_metrics_05['DetA'],
        'assa': hota_metrics_05['AssA'],
        'det_precision': hota_metrics_05['DetPrecision'],
        'det_recall': hota_metrics_05['DetRecall'],
        'loc_a': hota_metrics_05['LocA'],
        # Multi-alpha averaged (like official)
        'hota_avg': hota_metrics_multi['HOTA'],
        'deta_avg': hota_metrics_multi['DetA'],
        'assa_avg': hota_metrics_multi['AssA'],
        # Statistics
        'num_gt_detections': hota_metrics_05['num_gt_detections'],
        'num_pred_detections': hota_metrics_05['num_pred_detections'],
        'num_tp': hota_metrics_05['num_correct_detections'],
        'num_fn': hota_metrics_05['num_fn'],
        'num_fp': hota_metrics_05['num_fp'],
        # Legacy metrics
        'mean_iou': np.mean(all_ious) if all_ious else 0.0,
        'success_rate': successful_tracks / max(1, num_samples),
        'num_samples': num_samples,
        'num_frames': dataset.num_frames,
    }

    return metrics


def print_results(metrics: dict, checkpoint_path: str):
    """Print evaluation results in a formatted way"""
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS - Qwen2.5-VL-7B Object Tracking")
    print("Using OFFICIAL HOTA Implementation (matching TrackEval)")
    print("=" * 80)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Evaluation frames: {metrics['num_frames']} (TempRMOT baseline uses 8)")
    print(f"Samples evaluated: {metrics['num_samples']}")
    print("-" * 80)
    print("\n--- HOTA Metrics @ alpha=0.5 ---")
    print(f"HOTA:           {metrics['hota']:.2f}%")
    print(f"DetA:           {metrics['deta']:.2f}%")
    print(f"AssA:           {metrics['assa']:.2f}%")
    print(f"LocA:           {metrics['loc_a']:.2f}%")
    print(f"Det Precision:  {metrics['det_precision']:.2f}%")
    print(f"Det Recall:     {metrics['det_recall']:.2f}%")
    print("\n--- Multi-Alpha Averaged (like official) ---")
    print(f"HOTA (avg):     {metrics['hota_avg']:.2f}%")
    print(f"DetA (avg):     {metrics['deta_avg']:.2f}%")
    print(f"AssA (avg):     {metrics['assa_avg']:.2f}%")
    print("\n--- Detection Statistics ---")
    print(f"GT Detections:   {metrics['num_gt_detections']}")
    print(f"Pred Detections: {metrics['num_pred_detections']}")
    print(f"True Positives:  {metrics['num_tp']}")
    print(f"False Negatives: {metrics['num_fn']}")
    print(f"False Positives: {metrics['num_fp']}")
    print("-" * 80)
    print("\n--- Baseline Comparison ---")
    print(f"  TempRMOT (baseline):     35.04% HOTA, 22.97% DetA, 53.58% AssA")
    print(f"  Qwen2.5-VL-7B V1 (old):  39.94% HOTA (evaluated with 3 frames - unfair!)")
    print(f"  Qwen2.5-VL-3B V2 (best): 49.75% HOTA, 28.25% DetA, 87.60% AssA")
    print(f"  Qwen2.5-VL-7B V2 (this): {metrics['hota']:.2f}% HOTA, {metrics['deta']:.2f}% DetA, {metrics['assa']:.2f}% AssA")

    # Compare with baseline
    diff_baseline = metrics['hota'] - 35.04
    diff_3b_v2 = metrics['hota'] - 49.75
    diff_7b_v1 = metrics['hota'] - 39.94

    print(f"\n  --> {diff_baseline:+.2f}% vs TempRMOT baseline")
    print(f"  --> {diff_7b_v1:+.2f}% vs 7B V1")
    print(f"  --> {diff_3b_v2:+.2f}% vs 3B V2")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen2.5-VL-7B with OFFICIAL HOTA"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint directory"
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=8,
        help="Number of frames for evaluation (default: 8 to match TempRMOT testing)"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to evaluate. If not specified, evaluates on FULL test set (862 samples)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed output for each sample"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results JSON"
    )
    args = parser.parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    # Load config
    config = TrackingConfig.from_yaml()

    # Load model
    model, processor = load_7b_checkpoint(args.checkpoint)

    # Load dataset first to get total size
    print(f"\nLoading validation dataset with {args.num_frames} frames...")
    val_dataset = ReferKITTIDataset3B(
        config=config,
        split='val',
        processor=processor,
        include_all_objects=True,
        num_frames_override=args.num_frames
    )

    total_samples = len(val_dataset)

    # Determine number of samples to evaluate
    # Default: FULL test set (same as TempRMOT official)
    if args.num_samples is None:
        num_samples = total_samples  # Use all samples (default)
    else:
        num_samples = min(args.num_samples, total_samples)

    print("=" * 80)
    print("7B MODEL EVALUATION WITH OFFICIAL HOTA IMPLEMENTATION")
    print("=" * 80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Evaluation frames: {args.num_frames} (TempRMOT baseline uses 8)")
    print(f"Samples: {num_samples} / {total_samples} total")
    if num_samples == total_samples:
        print("Mode: FULL TEST SET (same as TempRMOT official)")
    else:
        print(f"Mode: Subset (use default for complete evaluation)")
    print(f"Seed: {args.seed}")
    print("=" * 80)

    # Evaluate
    metrics = evaluate_tracking(
        model=model,
        processor=processor,
        dataset=val_dataset,
        num_samples=num_samples,
        verbose=args.verbose
    )

    # Print results
    print_results(metrics, args.checkpoint)

    # Save results
    if args.output:
        output_path = args.output
    else:
        if num_samples == total_samples:
            output_path = os.path.join(
                os.path.dirname(args.checkpoint),
                f"eval_official_hota_{args.num_frames}frames_FULL.json"
            )
        else:
            output_path = os.path.join(
                os.path.dirname(args.checkpoint),
                f"eval_official_hota_{args.num_frames}frames_{num_samples}samples.json"
            )

    metrics['checkpoint'] = args.checkpoint
    metrics['seed'] = args.seed
    metrics['full_test_set'] = (num_samples == total_samples)
    metrics['total_test_samples'] = total_samples
    metrics['evaluation_method'] = 'official_hota_frame_by_frame'

    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
