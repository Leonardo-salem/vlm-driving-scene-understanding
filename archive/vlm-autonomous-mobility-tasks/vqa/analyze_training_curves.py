#!/usr/bin/env python3
"""
Training curve analysis for VQA investigation.
Analyzes loss curves from trainer_state.json files.
"""
import json
import os
import sys
from pathlib import Path

def extract_training_metrics(trainer_state_path: str) -> dict:
    """Extract training metrics from trainer_state.json."""
    with open(trainer_state_path) as f:
        state = json.load(f)

    log_history = state.get('log_history', [])

    metrics = {
        'steps': [],
        'losses': [],
        'grad_norms': [],
        'learning_rates': [],
        'epochs': []
    }

    for entry in log_history:
        if 'loss' in entry:
            metrics['steps'].append(entry.get('step', 0))
            metrics['losses'].append(entry.get('loss', 0))
            metrics['grad_norms'].append(entry.get('grad_norm', 0))
            metrics['learning_rates'].append(entry.get('learning_rate', 0))
            metrics['epochs'].append(entry.get('epoch', 0))

    return metrics

def analyze_metrics(metrics: dict, name: str = "Model") -> dict:
    """Analyze training metrics for issues."""
    losses = metrics['losses']
    grad_norms = metrics['grad_norms']
    steps = metrics['steps']

    analysis = {
        'name': name,
        'total_steps': len(steps),
        'loss_start': losses[0] if losses else None,
        'loss_end': losses[-1] if losses else None,
        'loss_min': min(losses) if losses else None,
        'loss_max': max(losses) if losses else None,
        'grad_norm_max': max(grad_norms) if grad_norms else None,
        'grad_norm_avg': sum(grad_norms) / len(grad_norms) if grad_norms else None,
        'spikes': [],
        'instabilities': []
    }

    # Detect loss spikes (loss > 2x previous)
    for i in range(1, len(losses)):
        if losses[i] > losses[i-1] * 2:
            analysis['spikes'].append({
                'step': steps[i],
                'loss_before': losses[i-1],
                'loss_after': losses[i],
                'grad_norm': grad_norms[i] if i < len(grad_norms) else None
            })

    # Detect gradient explosions (grad_norm > 50)
    for i, gn in enumerate(grad_norms):
        if gn > 50:
            analysis['instabilities'].append({
                'step': steps[i],
                'grad_norm': gn,
                'loss': losses[i] if i < len(losses) else None
            })

    return analysis

def print_analysis(analysis: dict):
    """Print formatted analysis."""
    print(f"\n{'='*60}")
    print(f"TRAINING ANALYSIS: {analysis['name']}")
    print(f"{'='*60}")
    print(f"Total training steps: {analysis['total_steps']}")
    print(f"Loss: {analysis['loss_start']:.4f} -> {analysis['loss_end']:.4f}")
    print(f"Loss range: [{analysis['loss_min']:.4f}, {analysis['loss_max']:.4f}]")
    print(f"Max gradient norm: {analysis['grad_norm_max']:.2f}")
    print(f"Avg gradient norm: {analysis['grad_norm_avg']:.2f}")

    if analysis['spikes']:
        print(f"\n⚠️  LOSS SPIKES DETECTED ({len(analysis['spikes'])}):")
        for spike in analysis['spikes']:
            print(f"   Step {spike['step']}: {spike['loss_before']:.2f} -> {spike['loss_after']:.2f} (grad_norm={spike['grad_norm']:.2f})")

    if analysis['instabilities']:
        print(f"\n⚠️  GRADIENT EXPLOSIONS DETECTED ({len(analysis['instabilities'])}):")
        for inst in analysis['instabilities'][:10]:  # Show first 10
            print(f"   Step {inst['step']}: grad_norm={inst['grad_norm']:.2f}, loss={inst['loss']:.2f}")

    return analysis

def generate_markdown_report(analyses: list, output_path: str):
    """Generate markdown report from analyses."""
    report = """# VQA Training Analysis Report

## Summary

This report analyzes training dynamics for VQA (Visual Question Answering) fine-tuning experiments.

"""

    for analysis in analyses:
        report += f"""
## {analysis['name']}

### Training Overview
- **Total Steps:** {analysis['total_steps']}
- **Starting Loss:** {analysis['loss_start']:.4f}
- **Final Loss:** {analysis['loss_end']:.4f}
- **Minimum Loss:** {analysis['loss_min']:.4f}
- **Maximum Loss:** {analysis['loss_max']:.4f}

### Gradient Statistics
- **Max Gradient Norm:** {analysis['grad_norm_max']:.2f}
- **Average Gradient Norm:** {analysis['grad_norm_avg']:.2f}

"""
        if analysis['spikes']:
            report += "### Loss Spikes\n"
            report += "| Step | Loss Before | Loss After | Grad Norm |\n"
            report += "|------|-------------|------------|----------|\n"
            for spike in analysis['spikes']:
                report += f"| {spike['step']} | {spike['loss_before']:.2f} | {spike['loss_after']:.2f} | {spike['grad_norm']:.2f} |\n"
            report += "\n"

        if analysis['instabilities']:
            report += "### Gradient Instabilities (grad_norm > 50)\n"
            report += "| Step | Grad Norm | Loss |\n"
            report += "|------|-----------|------|\n"
            for inst in analysis['instabilities']:
                report += f"| {inst['step']} | {inst['grad_norm']:.2f} | {inst['loss']:.2f} |\n"
            report += "\n"

    with open(output_path, 'w') as f:
        f.write(report)

    print(f"\nReport saved to: {output_path}")

def main():
    # Analyze 7B model (qwen25vl_final_alllinear)
    trainer_state_7b = "/data/lingoqa/ckpts/qwen25vl_final_alllinear/checkpoint-1900/trainer_state.json"

    analyses = []

    if os.path.exists(trainer_state_7b):
        print("Analyzing 7B model training...")
        metrics_7b = extract_training_metrics(trainer_state_7b)
        analysis_7b = analyze_metrics(metrics_7b, "Qwen2.5-VL-7B (LingoQA)")
        print_analysis(analysis_7b)
        analyses.append(analysis_7b)

        # Print loss curve data for visualization
        print("\n" + "="*60)
        print("LOSS CURVE DATA (7B)")
        print("="*60)
        print("Step\tLoss\tGrad_Norm")
        for i in range(min(20, len(metrics_7b['steps']))):  # First 20 entries
            print(f"{metrics_7b['steps'][i]}\t{metrics_7b['losses'][i]:.4f}\t{metrics_7b['grad_norms'][i]:.2f}")
        print("...")
        for i in range(-5, 0):  # Last 5 entries
            print(f"{metrics_7b['steps'][i]}\t{metrics_7b['losses'][i]:.4f}\t{metrics_7b['grad_norms'][i]:.2f}")

    # Check for 3B trainer state
    trainer_state_3b = "/extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized/trainer_state.json"
    checkpoints_3b = "/extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized/"

    # Check all 3B checkpoints for trainer_state.json
    if os.path.exists(checkpoints_3b):
        for item in sorted(os.listdir(checkpoints_3b)):
            if item.startswith('checkpoint-'):
                ts_path = os.path.join(checkpoints_3b, item, 'trainer_state.json')
                if os.path.exists(ts_path):
                    print(f"\nAnalyzing 3B checkpoint: {item}")
                    metrics_3b = extract_training_metrics(ts_path)
                    analysis_3b = analyze_metrics(metrics_3b, f"Qwen2.5-VL-3B ({item})")
                    print_analysis(analysis_3b)
                    analyses.append(analysis_3b)

    # Generate report
    if analyses:
        generate_markdown_report(analyses, "/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/training_analysis_report.md")

if __name__ == '__main__':
    main()
