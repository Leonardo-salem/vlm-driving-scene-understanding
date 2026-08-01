"""
Evaluate visual grounding predictions.

Matches Talk2Car official evaluation (eval.py) metrics:
- AP50 (primary leaderboard metric): % of predictions with IoU > 0.5 (strict, matching official eval.py)
- AP55, AP60, ..., AP95: % at each threshold (0.05 steps)
- AP50..95: mean of AP50-AP95 (COCO-style mAP)
- Mean IoU: average IoU across all samples

Talk2Car leaderboard baselines (AP50):
    VORAV: 77.7 | FA: 73.51 | Stacked VLBert: 71.0
    Sentence-BERT+FCOS3D: 70.1 | Vilbert: 68.9 | VL-Bert: 63.1

Usage:
    python evaluation/eval_grounding.py \
        --predictions results/predictions/qwen2.5-3b_grounding_qlora.json \
        --output results/metrics/qwen2.5-3b_grounding_qlora_metrics.json
"""

import argparse
import json
import os
import re

import numpy as np


def parse_bbox_from_text(text):
    """Extract bounding box coordinates from model output text.

    Our model outputs normalized [0, 1000] coords as: (x1, y1), (x2, y2)
    Returns [x1, y1, x2, y2] in whatever coordinate space was used.

    Supports formats:
        - (x1, y1), (x2, y2)
        - [x1, y1, x2, y2]
        - bbox: (x1, y1), (x2, y2)
        - bbox: x1, y1, x2, y2
    """
    # Pattern 1: (x1, y1), (x2, y2)
    match = re.search(r"\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)", text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]

    # Pattern 2: [x1, y1, x2, y2]
    match = re.search(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]

    # Pattern 3: individual numbers after bbox keyword
    match = re.search(r"bbox[:\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)", text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]

    return None


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2].

    Matches Talk2Car official jaccard() implementation.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    if union <= 0:
        return 0.0
    return inter / union


def evaluate_grounding(predictions):
    """Evaluate grounding predictions using Talk2Car official metrics.

    Args:
        predictions: list of dicts with 'prediction' and 'ground_truth' text fields

    Returns:
        dict with metric scores matching Talk2Car evaluation protocol
    """
    ious = []
    parse_failures = 0

    for pred in predictions:
        # Accept both field namings: our own eval scripts emit
        # prediction/ground_truth, LLaMA-Factory emits predict/label.
        pred_text = pred.get("prediction") or pred.get("predict") or ""
        gt_text = pred.get("ground_truth") or pred.get("label") or ""

        pred_bbox = parse_bbox_from_text(pred_text)
        gt_bbox = parse_bbox_from_text(gt_text)

        if pred_bbox is None or gt_bbox is None:
            parse_failures += 1
            ious.append(0.0)
            continue

        iou = compute_iou(pred_bbox, gt_bbox)
        ious.append(iou)

    ious = np.array(ious)
    n = len(ious)

    # Talk2Car official metrics: AP at thresholds 0.5 to 0.95 in 0.05 steps
    thresholds = np.arange(0.5, 1.0, 0.05).tolist()
    ap_per_threshold = {}
    for thresh in thresholds:
        key = f"AP{int(100 * thresh)}"
        ap_per_threshold[key] = float(np.mean(ious > thresh)) if n > 0 else 0

    # AP50..95 (COCO-style mAP)
    ap_values = list(ap_per_threshold.values())
    ap50_95 = float(np.mean(ap_values)) if ap_values else 0

    metrics = {
        "total_samples": n,
        "parse_failures": parse_failures,
        "parse_success_rate": (n - parse_failures) / n if n > 0 else 0,
        # Primary metric (Talk2Car leaderboard)
        "AP50": ap_per_threshold.get("AP50", 0),
        # COCO-style aggregate
        "AP50_95": ap50_95,
        # IoU statistics
        "mean_iou": float(np.mean(ious)) if n > 0 else 0,
        "median_iou": float(np.median(ious)) if n > 0 else 0,
    }

    # Add all individual AP thresholds
    metrics.update(ap_per_threshold)

    return metrics


def load_predictions(path):
    """Load predictions from either a JSON array or a JSONL file.

    LLaMA-Factory writes generated_predictions.jsonl (one object per line),
    while our own eval scripts write a JSON array. Accept both.
    """
    with open(path, "r") as f:
        text = f.read().strip()

    if not text:
        return []

    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        pass

    records = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path}: line {line_no} is neither valid JSON nor JSONL"
            ) from exc
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate visual grounding")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to predictions JSON file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for metrics JSON")
    args = parser.parse_args()

    predictions = load_predictions(args.predictions)

    metrics = evaluate_grounding(predictions)

    print("\n=== Visual Grounding Evaluation (Talk2Car) ===")
    print(f"Total samples:      {metrics['total_samples']}")
    print(f"Parse success rate: {metrics['parse_success_rate']:.1%}")
    print(f"Mean IoU:           {metrics['mean_iou']:.4f}")
    print(f"AP50 (primary):     {metrics['AP50']:.4f}")
    print(f"AP50..95 (mAP):     {metrics['AP50_95']:.4f}")

    # Print all AP thresholds
    thresholds = np.arange(0.5, 1.0, 0.05).tolist()
    for thresh in thresholds:
        key = f"AP{int(100 * thresh)}"
        print(f"  {key}:             {metrics[key]:.4f}")

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to: {args.output}")

    return metrics


if __name__ == "__main__":
    main()
