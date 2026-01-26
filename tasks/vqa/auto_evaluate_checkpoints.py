#!/usr/bin/env python3
"""
Automated checkpoint evaluation script for VQA training investigation.
Monitors for new checkpoints and evaluates them as they appear.
"""
import os
import sys
import time
import json
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

# Checkpoint steps to evaluate
CHECKPOINT_STEPS = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]

def get_existing_checkpoints(model_dir: str) -> list:
    """Get list of existing checkpoint directories."""
    checkpoints = []
    if not os.path.exists(model_dir):
        return checkpoints

    for item in os.listdir(model_dir):
        if item.startswith('checkpoint-'):
            try:
                step = int(item.split('-')[1])
                checkpoints.append(step)
            except (IndexError, ValueError):
                pass
    return sorted(checkpoints)

def evaluate_checkpoint(checkpoint_path: str, output_dir: str) -> dict:
    """Run evaluation for a single checkpoint."""
    step = int(checkpoint_path.split('-')[-1])
    pred_csv = os.path.join(output_dir, f'predictions_step{step}.csv')

    # Step 1: Generate predictions
    print(f"\n{'='*60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Evaluating checkpoint: {checkpoint_path}")
    print(f"{'='*60}")

    # Run eval_3b.py to generate predictions
    eval_cmd = [
        'python', '/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/eval_3b.py',
        '--adapter', checkpoint_path,
        '--pred_csv', pred_csv,
        '--max_tokens', '64'
    ]

    print(f"Running: {' '.join(eval_cmd)}")
    result = subprocess.run(eval_cmd, capture_output=True, text=True, cwd='/home/ubuntu/vlm-autonomous-mobility/tasks/vqa')

    if result.returncode != 0:
        print(f"ERROR generating predictions: {result.stderr}")
        return {'step': step, 'error': 'prediction_failed', 'stderr': result.stderr}

    print(result.stdout)

    # Step 2: Run LingoJudge evaluation
    if not os.path.exists(pred_csv):
        return {'step': step, 'error': 'no_predictions_file'}

    score_cmd = [
        'python', '/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/evaluate.py',
        '--predictions_path', pred_csv
    ]

    print(f"\nRunning scoring: {' '.join(score_cmd)}")
    result = subprocess.run(score_cmd, capture_output=True, text=True, cwd='/home/ubuntu/vlm-autonomous-mobility/tasks/vqa')

    if result.returncode != 0:
        print(f"ERROR scoring: {result.stderr}")
        return {'step': step, 'error': 'scoring_failed', 'stderr': result.stderr}

    # Parse score from output
    output = result.stdout
    print(output)

    score = None
    for line in output.split('\n'):
        if 'benchmark score' in line.lower():
            try:
                # Extract percentage
                import re
                match = re.search(r'(\d+\.?\d*)%', line)
                if match:
                    score = float(match.group(1))
            except:
                pass

    return {
        'step': step,
        'score': score,
        'predictions_file': pred_csv,
        'timestamp': datetime.now().isoformat()
    }

def get_loss_from_trainer_state(checkpoint_path: str) -> dict:
    """Extract loss info from trainer_state.json if available."""
    trainer_state_path = os.path.join(checkpoint_path, 'trainer_state.json')
    if not os.path.exists(trainer_state_path):
        return {}

    with open(trainer_state_path) as f:
        state = json.load(f)

    log_history = state.get('log_history', [])
    if not log_history:
        return {}

    # Get most recent loss entry
    last_entry = log_history[-1]
    return {
        'loss': last_entry.get('loss'),
        'grad_norm': last_entry.get('grad_norm'),
        'learning_rate': last_entry.get('learning_rate')
    }

def monitor_and_evaluate(model_dir: str, output_dir: str, interval: int = 60):
    """Monitor for new checkpoints and evaluate them."""
    evaluated = set()
    results = []
    results_file = os.path.join(output_dir, 'evaluation_results.json')

    # Load existing results
    if os.path.exists(results_file):
        with open(results_file) as f:
            results = json.load(f)
            evaluated = {r['step'] for r in results if 'step' in r}

    print(f"Starting checkpoint monitor for: {model_dir}")
    print(f"Results will be saved to: {results_file}")
    print(f"Already evaluated: {sorted(evaluated)}")

    while True:
        current_checkpoints = get_existing_checkpoints(model_dir)
        new_checkpoints = [c for c in current_checkpoints if c not in evaluated]

        if new_checkpoints:
            for step in new_checkpoints:
                checkpoint_path = os.path.join(model_dir, f'checkpoint-{step}')

                # Get loss info
                loss_info = get_loss_from_trainer_state(checkpoint_path)

                # Evaluate
                result = evaluate_checkpoint(checkpoint_path, output_dir)
                result.update(loss_info)

                results.append(result)
                evaluated.add(step)

                # Save results
                with open(results_file, 'w') as f:
                    json.dump(results, f, indent=2)

                print(f"\n{'='*60}")
                print(f"RESULT for step {step}: Score = {result.get('score', 'N/A')}%")
                print(f"Loss = {result.get('loss', 'N/A')}, Grad Norm = {result.get('grad_norm', 'N/A')}")
                print(f"{'='*60}\n")

        # Check if training is complete
        if 2000 in evaluated:
            print("\nTraining complete! All checkpoints evaluated.")
            break

        # Wait before checking again
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Waiting {interval}s... (Current checkpoints: {current_checkpoints})")
        time.sleep(interval)

    return results

def evaluate_single(checkpoint_path: str, output_dir: str):
    """Evaluate a single checkpoint."""
    os.makedirs(output_dir, exist_ok=True)
    result = evaluate_checkpoint(checkpoint_path, output_dir)
    print(f"\nFinal result: {json.dumps(result, indent=2)}")
    return result

def main():
    parser = argparse.ArgumentParser(description='Automated VQA checkpoint evaluation')
    parser.add_argument('--model_dir', default='/extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized',
                       help='Directory containing checkpoints')
    parser.add_argument('--output_dir', default='/extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized/eval_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--single', type=str, default=None,
                       help='Evaluate a single checkpoint path')
    parser.add_argument('--interval', type=int, default=300,
                       help='Check interval in seconds (default: 300)')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.single:
        evaluate_single(args.single, args.output_dir)
    else:
        monitor_and_evaluate(args.model_dir, args.output_dir, args.interval)

if __name__ == '__main__':
    main()
