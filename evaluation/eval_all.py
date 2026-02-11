"""
Run all evaluations for a given experiment or across all experiments.

This script orchestrates the evaluation pipeline:
1. Loads model predictions from results/predictions/
2. Determines task type from the filename
3. Runs the appropriate evaluation (grounding, VQA, trajectory)
4. Saves metrics to results/metrics/
5. Generates a summary comparison across experiments

Usage:
    # Evaluate a single experiment
    python evaluation/eval_all.py \
        --experiment qwen2.5-3b_grounding_qlora

    # Evaluate all experiments with predictions
    python evaluation/eval_all.py --all

    # With LLM judge for VQA
    python evaluation/eval_all.py --all --llm-judge
"""

import argparse
import glob
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.eval_grounding import evaluate_grounding
from evaluation.eval_trajectory import evaluate_trajectory
from evaluation.eval_vqa import evaluate_vqa


PREDICTIONS_DIR = "results/predictions"
METRICS_DIR = "results/metrics"


def detect_task(experiment_name):
    """Detect task type from experiment name."""
    if "grounding" in experiment_name:
        return "grounding"
    elif "vqa" in experiment_name:
        return "vqa"
    elif "trajectory" in experiment_name:
        return "trajectory"
    elif "multitask" in experiment_name:
        return "multitask"
    return None


def evaluate_single(experiment_name, predictions, use_llm_judge=False, judge_samples=200):
    """Evaluate a single experiment's predictions.

    Returns dict with metrics for each task found.
    """
    task = detect_task(experiment_name)
    all_metrics = {"experiment": experiment_name}

    if task == "grounding":
        all_metrics["grounding"] = evaluate_grounding(predictions)

    elif task == "vqa":
        all_metrics["vqa"] = evaluate_vqa(predictions, use_llm_judge, judge_samples)

    elif task == "trajectory":
        all_metrics["trajectory"] = evaluate_trajectory(predictions)

    elif task == "multitask":
        # Split predictions by task prefix in the id field
        grounding_preds = []
        vqa_preds = []
        trajectory_preds = []

        for p in predictions:
            sample_id = p.get("id", "")
            if sample_id.startswith("talk2car"):
                grounding_preds.append(p)
            elif sample_id.startswith("lingoqa"):
                vqa_preds.append(p)
            elif sample_id.startswith("covla"):
                trajectory_preds.append(p)

        if grounding_preds:
            all_metrics["grounding"] = evaluate_grounding(grounding_preds)
        if vqa_preds:
            all_metrics["vqa"] = evaluate_vqa(vqa_preds, use_llm_judge, judge_samples)
        if trajectory_preds:
            all_metrics["trajectory"] = evaluate_trajectory(trajectory_preds)
    else:
        print(f"  WARNING: Could not detect task for '{experiment_name}'")
        return all_metrics

    return all_metrics


def run_evaluation(experiment_name, use_llm_judge=False, judge_samples=200):
    """Load predictions, evaluate, save metrics."""
    pred_file = os.path.join(PREDICTIONS_DIR, f"{experiment_name}.json")

    if not os.path.exists(pred_file):
        print(f"  Predictions not found: {pred_file}")
        return None

    print(f"\n{'='*60}")
    print(f"Evaluating: {experiment_name}")
    print(f"{'='*60}")

    with open(pred_file, "r") as f:
        predictions = json.load(f)

    metrics = evaluate_single(experiment_name, predictions, use_llm_judge, judge_samples)

    # Save metrics
    os.makedirs(METRICS_DIR, exist_ok=True)
    output_file = os.path.join(METRICS_DIR, f"{experiment_name}_metrics.json")
    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"  Metrics saved to: {output_file}")
    return metrics


def generate_summary(all_metrics):
    """Generate a summary table across all experiments."""
    if not all_metrics:
        print("No metrics to summarize.")
        return

    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}")

    # Group by task
    grounding_results = []
    vqa_results = []
    trajectory_results = []

    for m in all_metrics:
        name = m.get("experiment", "unknown")
        if "grounding" in m:
            g = m["grounding"]
            grounding_results.append({
                "experiment": name,
                "AP50": g.get("AP50", 0),
                "AP50_95": g.get("AP50_95", 0),
                "mean_iou": g.get("mean_iou", 0),
                "parse_rate": g.get("parse_success_rate", 0),
            })
        if "vqa" in m:
            v = m["vqa"]
            vqa_results.append({
                "experiment": name,
                "exact_match": v.get("exact_match", 0),
                "BLEU-4": v.get("BLEU-4", 0) or 0,
                "ROUGE-L": v.get("ROUGE-L", 0) or 0,
                "llm_judge": v.get("llm_judge_mean", None),
            })
        if "trajectory" in m:
            t = m["trajectory"]
            trajectory_results.append({
                "experiment": name,
                "ADE_1s": t.get("ADE_1s", float("inf")),
                "ADE_3s": t.get("ADE_3s", float("inf")),
                "FDE_3s": t.get("FDE_3s", float("inf")),
                "parse_rate": t.get("parse_success_rate", 0),
            })

    # Print grounding results
    if grounding_results:
        print("\n--- Visual Grounding (Talk2Car) ---")
        print(f"{'Experiment':<45} {'AP50':>8} {'AP50..95':>8} {'mIoU':>8} {'Parse%':>8}")
        print("-" * 80)
        for r in sorted(grounding_results, key=lambda x: x["AP50"], reverse=True):
            print(f"{r['experiment']:<45} {r['AP50']:>8.4f} {r['AP50_95']:>8.4f} {r['mean_iou']:>8.4f} {r['parse_rate']:>7.1%}")

    # Print VQA results
    if vqa_results:
        print("\n--- VQA ---")
        header = f"{'Experiment':<45} {'EM':>8} {'BLEU-4':>8} {'ROUGE-L':>8}"
        if any(r["llm_judge"] is not None for r in vqa_results):
            header += f" {'Judge':>8}"
        print(header)
        print("-" * (72 + (8 if any(r["llm_judge"] is not None for r in vqa_results) else 0)))
        for r in sorted(vqa_results, key=lambda x: x["ROUGE-L"], reverse=True):
            line = f"{r['experiment']:<45} {r['exact_match']:>8.4f} {r['BLEU-4']:>8.4f} {r['ROUGE-L']:>8.4f}"
            if r["llm_judge"] is not None:
                line += f" {r['llm_judge']:>8.2f}"
            print(line)

    # Print trajectory results
    if trajectory_results:
        print("\n--- Trajectory Prediction ---")
        print(f"{'Experiment':<45} {'ADE@1s':>8} {'ADE@3s':>8} {'FDE@3s':>8} {'Parse%':>8}")
        print("-" * 80)
        for r in sorted(trajectory_results, key=lambda x: x["ADE_3s"]):
            print(f"{r['experiment']:<45} {r['ADE_1s']:>8.4f} {r['ADE_3s']:>8.4f} {r['FDE_3s']:>8.4f} {r['parse_rate']:>7.1%}")

    # Save summary
    summary_file = os.path.join(METRICS_DIR, "summary.json")
    summary = {
        "grounding": grounding_results,
        "vqa": vqa_results,
        "trajectory": trajectory_results,
    }
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description="Run all evaluations")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Single experiment name to evaluate")
    parser.add_argument("--all", action="store_true",
                        help="Evaluate all experiments with predictions")
    parser.add_argument("--llm-judge", action="store_true",
                        help="Use LLM-as-Judge for VQA (requires OPENAI_API_KEY)")
    parser.add_argument("--judge-samples", type=int, default=200,
                        help="Max samples for LLM judge")
    args = parser.parse_args()

    if not args.experiment and not args.all:
        parser.print_help()
        print("\nERROR: Specify --experiment NAME or --all")
        sys.exit(1)

    all_metrics = []

    if args.experiment:
        metrics = run_evaluation(args.experiment, args.llm_judge, args.judge_samples)
        if metrics:
            all_metrics.append(metrics)
    elif args.all:
        # Find all prediction files
        pred_pattern = os.path.join(PREDICTIONS_DIR, "*.json")
        pred_files = sorted(glob.glob(pred_pattern))

        if not pred_files:
            print(f"No prediction files found in {PREDICTIONS_DIR}/")
            print("Run inference first to generate predictions.")
            sys.exit(1)

        print(f"Found {len(pred_files)} prediction files")

        for pred_file in pred_files:
            experiment_name = os.path.splitext(os.path.basename(pred_file))[0]
            metrics = run_evaluation(experiment_name, args.llm_judge, args.judge_samples)
            if metrics:
                all_metrics.append(metrics)

    generate_summary(all_metrics)


if __name__ == "__main__":
    main()
