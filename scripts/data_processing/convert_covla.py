"""
Convert CoVLA dataset to LLaMA-Factory ShareGPT format for reasoning + trajectory.

CoVLA format (HuggingFace dataset):
    {frame_id, image_path, image, caption, trajectory (60 x [x,y,z]),
     vehicle_state: {vEgo, aEgo, steeringAngleDeg, ...}}

Output format (ShareGPT):
    [{id, conversations: [{from, value}], images: [path]}]

The model learns to output BOTH text reasoning AND numerical trajectory waypoints.

Usage:
    python scripts/data_processing/convert_covla.py \
        --output-dir data/processed \
        --dataset-name turing-motors/CoVLA-Dataset-Mini   # or full dataset
        --num-waypoints 6        # subsample to 6 waypoints (3s at 0.5s intervals)
        --val-ratio 0.2
"""

import argparse
import json
import os
import random
from pathlib import Path

from tqdm import tqdm

try:
    from datasets import load_dataset
except ImportError:
    print("datasets library required: pip install datasets")
    raise


def subsample_trajectory(trajectory, num_waypoints=6, total_duration_s=3.0):
    """Subsample 60 trajectory points to num_waypoints at future time steps.

    CoVLA trajectory: 60 points over 3 seconds at 20Hz.
    Index 0 = current ego position (always 0,0,0) — must be SKIPPED.
    Standard output: 6 waypoints at 0.5s intervals starting from t=0.5s.

    For 60 points at 20Hz: idx 10=0.5s, 20=1.0s, 30=1.5s, 40=2.0s, 50=2.5s, 59=2.95s

    Args:
        trajectory: list of [x, y, z] points (60 points)
        num_waypoints: target number of waypoints
        total_duration_s: total time horizon in seconds

    Returns:
        list of (x, y) tuples, rounded to 2 decimal places
    """
    if not trajectory or len(trajectory) == 0:
        return []

    n = len(trajectory)
    freq = n / total_duration_s  # 20Hz

    # Sample at 0.5s intervals starting from 0.5s (skip index 0 = current position)
    # At 20Hz: idx 0=t0.0s, idx 10=t0.5s, idx 20=t1.0s, ..., idx 59=t2.95s
    indices = []
    for i in range(1, num_waypoints + 1):
        t = i * (total_duration_s / num_waypoints)  # 0.5, 1.0, 1.5, 2.0, 2.5, 3.0
        idx = min(int(round(t * freq)), n - 1)
        indices.append(idx)

    waypoints = []
    for idx in indices:
        point = trajectory[idx]
        # Extract x, y (ignore z which is usually near-zero)
        x = round(float(point[0]), 2)
        y = round(float(point[1]), 2)
        waypoints.append((x, y))

    return waypoints


def format_waypoints(waypoints):
    """Format waypoints as a readable string."""
    lines = []
    dt = 0.5  # seconds between waypoints
    for i, (x, y) in enumerate(waypoints):
        t = dt * (i + 1)
        lines.append(f"  t={t:.1f}s: ({x}, {y})")
    return "\n".join(lines)


def convert_sample(sample, sample_idx, image_save_dir, num_waypoints=6):
    """Convert a single CoVLA sample to ShareGPT format."""
    caption = sample.get("caption", "")
    trajectory = sample.get("trajectory", [])
    vehicle_state = sample.get("vehicle_state", {})
    image = sample.get("image", None)
    image_path_orig = sample.get("image_path", "")

    if not caption or not trajectory:
        return None

    # Save image if it's a PIL image object
    if image is not None:
        image_filename = f"covla_{sample_idx:06d}.jpg"
        rel_image_path = os.path.join("raw/covla/images", image_filename)
        full_save_path = os.path.join(image_save_dir, image_filename)

        if not os.path.exists(full_save_path):
            os.makedirs(os.path.dirname(full_save_path), exist_ok=True)
            try:
                image.save(full_save_path, "JPEG", quality=90)
            except Exception:
                return None
    elif image_path_orig:
        rel_image_path = os.path.join("raw/covla", image_path_orig)
    else:
        return None

    # Subsample trajectory
    waypoints = subsample_trajectory(trajectory, num_waypoints=num_waypoints)
    if not waypoints:
        return None

    # Extract vehicle state for context
    speed = vehicle_state.get("vEgo", 0)
    accel = vehicle_state.get("aEgo", 0)
    steering = vehicle_state.get("steeringAngleDeg", 0)

    # Build user prompt
    user_prompt = (
        f"<image>\n"
        f"[REASONING_TRAJECTORY] Analyze this driving scene. Describe what is happening, "
        f"assess potential risks, and predict the ego-vehicle trajectory for the next 3 seconds.\n\n"
        f"Current vehicle state:\n"
        f"  Speed: {speed:.1f} m/s\n"
        f"  Acceleration: {accel:.2f} m/s²\n"
        f"  Steering angle: {steering:.1f}°"
    )

    # Build assistant response with BOTH reasoning AND trajectory
    waypoints_str = format_waypoints(waypoints)
    assistant_response = (
        f"## Scene Analysis\n"
        f"{caption}\n\n"
        f"## Trajectory Prediction (3s, {num_waypoints} waypoints at 0.5s intervals)\n"
        f"Coordinates (x, y) in meters relative to current ego position:\n"
        f"{waypoints_str}"
    )

    return {
        "id": f"covla_{sample_idx:06d}",
        "conversations": [
            {"from": "human", "value": user_prompt},
            {"from": "gpt", "value": assistant_response},
        ],
        "images": [rel_image_path],
    }


def main():
    parser = argparse.ArgumentParser(description="Convert CoVLA to ShareGPT format")
    parser.add_argument("--output-dir", type=str, default="data/processed",
                        help="Output directory for processed data")
    parser.add_argument("--dataset-name", type=str,
                        default="turing-motors/CoVLA-Dataset-Mini",
                        help="HuggingFace dataset name")
    parser.add_argument("--image-save-dir", type=str,
                        default="data/raw/covla/images",
                        help="Directory to save extracted images")
    parser.add_argument("--num-waypoints", type=int, default=6,
                        help="Number of trajectory waypoints (default: 6 = 3s at 0.5s)")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="Validation split ratio")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Max samples to process (0 = all)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.image_save_dir, exist_ok=True)

    print(f"Loading CoVLA dataset: {args.dataset_name}...")
    try:
        dataset = load_dataset(args.dataset_name, split="train")
    except Exception as e:
        print(
            f"ERROR: Could not load dataset '{args.dataset_name}'\n"
            f"Error: {e}\n\n"
            f"Make sure you have access. Apply at:\n"
            f"  Mini: https://huggingface.co/datasets/turing-motors/CoVLA-Dataset-Mini\n"
            f"  Full: https://huggingface.co/datasets/turing-motors/CoVLA-Dataset\n\n"
            f"Then login: huggingface-cli login"
        )
        return

    if args.max_samples > 0:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    print(f"Processing {len(dataset)} samples...")

    converted = []
    skipped = 0

    for idx in tqdm(range(len(dataset)), desc="Converting"):
        sample = dataset[idx]
        result = convert_sample(sample, idx, args.image_save_dir, args.num_waypoints)
        if result:
            converted.append(result)
        else:
            skipped += 1

    # Split into train/val
    random.seed(args.seed)
    random.shuffle(converted)
    val_size = int(len(converted) * args.val_ratio)
    val_data = converted[:val_size]
    train_data = converted[val_size:]

    # Save
    train_file = os.path.join(args.output_dir, "trajectory_train.json")
    val_file = os.path.join(args.output_dir, "trajectory_val.json")

    with open(train_file, "w") as f:
        json.dump(train_data, f, indent=2)

    with open(val_file, "w") as f:
        json.dump(val_data, f, indent=2)

    print(f"\nResults:")
    print(f"  Train: {len(train_data)} samples → {train_file}")
    print(f"  Val:   {len(val_data)} samples → {val_file}")
    print(f"  Skipped: {skipped}")
    print(f"  Waypoints per sample: {args.num_waypoints}")


if __name__ == "__main__":
    main()
