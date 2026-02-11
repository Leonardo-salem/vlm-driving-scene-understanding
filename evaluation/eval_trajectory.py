"""
Evaluate trajectory prediction + reasoning quality.

Metrics:
- ADE (Average Displacement Error) at 1s, 2s, 3s
- FDE (Final Displacement Error) at 3s
- Reasoning quality via LLM-as-Judge (optional)
- Waypoint parse success rate

Usage:
    python evaluation/eval_trajectory.py \
        --predictions results/predictions/qwen2.5-3b_trajectory_qlora.json \
        --output results/metrics/qwen2.5-3b_trajectory_qlora_metrics.json
"""

import argparse
import json
import os
import re

import numpy as np


def parse_waypoints_from_text(text):
    """Extract trajectory waypoints from model output text.

    Supports formats:
        - t=0.5s: (x, y)
        - (x, y), (x, y), ...
        - [(x, y), (x, y), ...]
    """
    # Pattern 1: t=X.Xs: (x, y) format (our standard format)
    matches = re.findall(r"t=[\d.]+s:\s*\(([-\d.]+),\s*([-\d.]+)\)", text)
    if matches:
        return [(float(x), float(y)) for x, y in matches]

    # Pattern 2: (x, y) pairs
    matches = re.findall(r"\(([-\d.]+),\s*([-\d.]+)\)", text)
    if len(matches) >= 2:
        return [(float(x), float(y)) for x, y in matches]

    # Pattern 3: [x, y] pairs
    matches = re.findall(r"\[([-\d.]+),\s*([-\d.]+)\]", text)
    if len(matches) >= 2:
        return [(float(x), float(y)) for x, y in matches]

    return None


def compute_ade(pred_waypoints, gt_waypoints):
    """Compute Average Displacement Error between predicted and ground truth waypoints."""
    n = min(len(pred_waypoints), len(gt_waypoints))
    if n == 0:
        return float("inf")

    total_error = 0.0
    for i in range(n):
        dx = pred_waypoints[i][0] - gt_waypoints[i][0]
        dy = pred_waypoints[i][1] - gt_waypoints[i][1]
        total_error += np.sqrt(dx**2 + dy**2)

    return total_error / n


def compute_fde(pred_waypoints, gt_waypoints):
    """Compute Final Displacement Error (error at the last waypoint)."""
    if not pred_waypoints or not gt_waypoints:
        return float("inf")

    n = min(len(pred_waypoints), len(gt_waypoints))
    dx = pred_waypoints[n - 1][0] - gt_waypoints[n - 1][0]
    dy = pred_waypoints[n - 1][1] - gt_waypoints[n - 1][1]
    return np.sqrt(dx**2 + dy**2)


def compute_ade_at_time(pred_waypoints, gt_waypoints, time_s, dt=0.5):
    """Compute ADE up to a specific time horizon.

    Args:
        time_s: time horizon in seconds (1, 2, or 3)
        dt: time between waypoints (0.5s for standard 6-waypoint format)
    """
    n_waypoints = int(time_s / dt)
    pred_subset = pred_waypoints[:n_waypoints]
    gt_subset = gt_waypoints[:n_waypoints]
    return compute_ade(pred_subset, gt_subset)


def evaluate_trajectory(predictions):
    """Evaluate trajectory predictions.

    Args:
        predictions: list of dicts with 'prediction' and 'ground_truth' text fields

    Returns:
        dict with metric scores
    """
    all_ade_1s = []
    all_ade_2s = []
    all_ade_3s = []
    all_fde_3s = []
    parse_failures = 0

    for pred in predictions:
        pred_text = pred.get("prediction", "")
        gt_text = pred.get("ground_truth", "")

        pred_wp = parse_waypoints_from_text(pred_text)
        gt_wp = parse_waypoints_from_text(gt_text)

        if pred_wp is None or gt_wp is None:
            parse_failures += 1
            continue

        # Compute metrics at different horizons
        ade_1s = compute_ade_at_time(pred_wp, gt_wp, 1.0)
        ade_2s = compute_ade_at_time(pred_wp, gt_wp, 2.0)
        ade_3s = compute_ade_at_time(pred_wp, gt_wp, 3.0)
        fde_3s = compute_fde(pred_wp, gt_wp)

        all_ade_1s.append(ade_1s)
        all_ade_2s.append(ade_2s)
        all_ade_3s.append(ade_3s)
        all_fde_3s.append(fde_3s)

    n_valid = len(all_ade_3s)
    n_total = len(predictions)

    metrics = {
        "total_samples": n_total,
        "valid_samples": n_valid,
        "parse_failures": parse_failures,
        "parse_success_rate": n_valid / n_total if n_total > 0 else 0,
        "ADE_1s": float(np.mean(all_ade_1s)) if all_ade_1s else float("inf"),
        "ADE_2s": float(np.mean(all_ade_2s)) if all_ade_2s else float("inf"),
        "ADE_3s": float(np.mean(all_ade_3s)) if all_ade_3s else float("inf"),
        "FDE_3s": float(np.mean(all_fde_3s)) if all_fde_3s else float("inf"),
        "ADE_1s_std": float(np.std(all_ade_1s)) if all_ade_1s else 0,
        "ADE_2s_std": float(np.std(all_ade_2s)) if all_ade_2s else 0,
        "ADE_3s_std": float(np.std(all_ade_3s)) if all_ade_3s else 0,
        "FDE_3s_std": float(np.std(all_fde_3s)) if all_fde_3s else 0,
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate trajectory prediction")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to predictions JSON file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for metrics JSON")
    args = parser.parse_args()

    with open(args.predictions, "r") as f:
        predictions = json.load(f)

    metrics = evaluate_trajectory(predictions)

    print("\n=== Trajectory Prediction Evaluation ===")
    print(f"Total samples:      {metrics['total_samples']}")
    print(f"Parse success rate: {metrics['parse_success_rate']:.1%}")
    print(f"ADE @ 1s:           {metrics['ADE_1s']:.4f} m (std: {metrics['ADE_1s_std']:.4f})")
    print(f"ADE @ 2s:           {metrics['ADE_2s']:.4f} m (std: {metrics['ADE_2s_std']:.4f})")
    print(f"ADE @ 3s:           {metrics['ADE_3s']:.4f} m (std: {metrics['ADE_3s_std']:.4f})")
    print(f"FDE @ 3s:           {metrics['FDE_3s']:.4f} m (std: {metrics['FDE_3s_std']:.4f})")

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to: {args.output}")

    return metrics


if __name__ == "__main__":
    main()
