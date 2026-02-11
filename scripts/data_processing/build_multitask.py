"""
Combine individual task datasets into a balanced multi-task training dataset.

Uses temperature-based sampling to balance tasks of different sizes.
Formula: p(task_i) ~ |task_i|^alpha

  alpha=1.0  → proportional to dataset size (no rebalancing)
  alpha=0.5  → square-root scaling (recommended, balances without over-sampling)
  alpha=0.0  → equal proportion per task

Usage:
    python scripts/data_processing/build_multitask.py \
        --input-dir data/processed \
        --output-dir data/processed \
        --alpha 0.5 \
        --seed 42
"""

import argparse
import json
import os
import random


def load_json(filepath):
    """Load a JSON file, return empty list if not found."""
    if not os.path.exists(filepath):
        print(f"  WARNING: {filepath} not found, skipping")
        return []
    with open(filepath, "r") as f:
        return json.load(f)


def sample_dataset(data, target_size, seed=42):
    """Sample target_size items from data (with replacement if data is smaller)."""
    if not data:
        return []

    rng = random.Random(seed)

    if len(data) >= target_size:
        return rng.sample(data, target_size)
    else:
        # Oversample: repeat data + sample remainder
        repeats = target_size // len(data)
        remainder = target_size % len(data)
        result = data * repeats + rng.sample(data, remainder)
        return result


def main():
    parser = argparse.ArgumentParser(description="Build multi-task dataset")
    parser.add_argument("--input-dir", type=str, default="data/processed")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Temperature exponent for task balancing "
                             "(0=equal, 0.5=sqrt, 1=proportional)")
    parser.add_argument("--total-size", type=int, default=0,
                        help="Total dataset size (0 = sum of all available)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Temperature sampling with alpha={args.alpha}")
    print("Loading task datasets...")

    for split in ["train", "val"]:
        grounding = load_json(os.path.join(args.input_dir, f"grounding_{split}.json"))
        vqa = load_json(os.path.join(args.input_dir, f"vqa_{split}.json"))
        trajectory = load_json(os.path.join(args.input_dir, f"trajectory_{split}.json"))

        sizes = {"grounding": len(grounding), "vqa": len(vqa), "trajectory": len(trajectory)}
        available = sum(sizes.values())
        if available == 0:
            print(f"  No data available for {split} split, skipping")
            continue

        # Temperature-based proportions: p(task) ~ |task|^alpha
        weights = {k: v ** args.alpha for k, v in sizes.items() if v > 0}
        total_weight = sum(weights.values())
        proportions = {k: w / total_weight for k, w in weights.items()}

        # Determine total size
        if args.total_size > 0:
            total = args.total_size
        else:
            total = available

        # Calculate per-task sample counts
        task_names = list(proportions.keys())
        n_per_task = {}
        remaining = total
        for i, k in enumerate(task_names):
            if i == len(task_names) - 1:
                n_per_task[k] = remaining
            else:
                n_per_task[k] = int(total * proportions[k])
                remaining -= n_per_task[k]

        print(f"\n{split.upper()} split composition (alpha={args.alpha}):")
        for k in task_names:
            epochs = n_per_task[k] / sizes[k] if sizes[k] > 0 else 0
            print(f"  {k:>12s}: {n_per_task[k]:>8,} samples "
                  f"({proportions[k]:>5.1%}), "
                  f"~{epochs:.1f}x effective epochs")

        # Sample each task
        task_data = {"grounding": grounding, "vqa": vqa, "trajectory": trajectory}
        sampled = []
        for i, k in enumerate(task_names):
            sampled.extend(sample_dataset(task_data[k], n_per_task[k], args.seed + i))

        # Shuffle
        random.seed(args.seed)
        random.shuffle(sampled)

        # Save
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = os.path.join(args.output_dir, f"multitask_{split}.json")
        with open(output_file, "w") as f:
            json.dump(sampled, f, indent=2)

        print(f"  Total: {len(sampled):,} samples -> {output_file}")

        # Verify actual composition
        task_counts = {}
        for sample in sampled:
            sample_id = sample.get("id", "")
            if sample_id.startswith("talk2car"):
                task_counts["grounding"] = task_counts.get("grounding", 0) + 1
            elif sample_id.startswith("lingoqa"):
                task_counts["vqa"] = task_counts.get("vqa", 0) + 1
            elif sample_id.startswith("covla"):
                task_counts["trajectory"] = task_counts.get("trajectory", 0) + 1
            else:
                task_counts["other"] = task_counts.get("other", 0) + 1

        print(f"  Actual composition: {task_counts}")


if __name__ == "__main__":
    main()
