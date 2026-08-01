"""
Evaluation script for Talk2Car-Trajectory VLA model.

Computes metrics on the test set and compares to CNN baseline.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tasks.vla_talk2car.dataset import Talk2CarTrajectoryDataset, collate_fn
from tasks.vla_talk2car.model import Qwen25VL_VLA, compute_ade, compute_fde


def load_model(
    checkpoint_path: str,
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    use_autoregressive: bool = True,
    gru_hidden_dim: int = 256,
    num_gru_layers: int = 2,
):
    """Load model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")

    # Initialize model
    model = Qwen25VL_VLA(
        model_name=model_name,
        num_waypoints=20,
        lora_r=64,
        lora_alpha=128,
        freeze_vision=True,
        use_autoregressive=use_autoregressive,
        gru_hidden_dim=gru_hidden_dim,
        num_gru_layers=num_gru_layers,
    )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    # Print checkpoint info
    if "epoch" in checkpoint:
        print(f"  Checkpoint epoch: {checkpoint['epoch']}")
    if "global_step" in checkpoint:
        print(f"  Checkpoint step: {checkpoint['global_step']}")
    if "best_ade" in checkpoint:
        print(f"  Best val ADE: {checkpoint['best_ade']:.2f}m")

    model.eval()
    return model


def evaluate(
    checkpoint_path: str,
    data_root: str,
    split: str = "test",
    batch_size: int = 4,
    num_workers: int = 4,
    max_samples: int = None,
    use_autoregressive: bool = True,
    gru_hidden_dim: int = 256,
    num_gru_layers: int = 2,
):
    """
    Evaluate model on dataset.

    Returns:
        Dictionary with metrics
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = load_model(
        checkpoint_path,
        use_autoregressive=use_autoregressive,
        gru_hidden_dim=gru_hidden_dim,
        num_gru_layers=num_gru_layers,
    )
    model = model.to(device)

    # Load processor
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True)

    # Load dataset
    dataset = Talk2CarTrajectoryDataset(
        data_root=data_root,
        split=split,
        num_waypoints=20,
        processor=processor,
        unrolled=True,
        use_frontal=True,
        use_top_down=True,
    )

    if max_samples:
        # Subset dataset for quick evaluation
        indices = list(range(min(max_samples, len(dataset))))
        dataset = torch.utils.data.Subset(dataset, indices)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    print(f"\nEvaluating on {split} set ({len(dataset)} samples)...")

    # Metrics accumulation
    all_ade = []
    all_fde = []
    all_losses = []

    # Per-sample results for detailed analysis
    sample_results = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)
            trajectories = batch["trajectories"].to(device)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

            pred_trajectory = outputs["trajectory"]

            # Compute batch metrics
            loss = model.compute_loss(pred_trajectory, trajectories)

            # Per-sample metrics
            for i in range(pred_trajectory.shape[0]):
                pred_i = pred_trajectory[i:i+1]
                gt_i = trajectories[i:i+1]
                ade_i = compute_ade(pred_i, gt_i).item()
                fde_i = compute_fde(pred_i, gt_i).item()

                all_ade.append(ade_i)
                all_fde.append(fde_i)

                sample_results.append({
                    "batch_idx": batch_idx,
                    "sample_idx": batch_idx * batch_size + i,
                    "command": batch["commands"][i] if i < len(batch["commands"]) else "",
                    "ade": ade_i,
                    "fde": fde_i,
                })

            all_losses.append(loss.item())

    # Compute aggregate metrics
    all_ade = np.array(all_ade)
    all_fde = np.array(all_fde)

    metrics = {
        "split": split,
        "num_samples": len(all_ade),
        "checkpoint": checkpoint_path,
        "timestamp": datetime.now().isoformat(),

        # Main metrics
        "path_ade_mean": float(np.mean(all_ade)),
        "path_ade_std": float(np.std(all_ade)),
        "path_ade_median": float(np.median(all_ade)),

        "fde_mean": float(np.mean(all_fde)),
        "fde_std": float(np.std(all_fde)),
        "fde_median": float(np.median(all_fde)),

        "loss_mean": float(np.mean(all_losses)),

        # Percentile metrics
        "pa_at_2m": float(np.mean(all_fde < 2.0) * 100),  # % of samples with FDE < 2m
        "pa_at_4m": float(np.mean(all_fde < 4.0) * 100),  # % of samples with FDE < 4m
        "pa_at_6m": float(np.mean(all_fde < 6.0) * 100),  # % of samples with FDE < 6m

        # Baseline comparison
        "cnn_baseline_ade": 5.01,
        "cnn_baseline_fde": 8.46,
        "beats_cnn_ade": float(np.mean(all_ade)) < 5.01,
        "beats_cnn_fde": float(np.mean(all_fde)) < 8.46,
    }

    return metrics, sample_results


def print_results(metrics: dict):
    """Print evaluation results in a nice format."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Split: {metrics['split']}")
    print(f"Samples: {metrics['num_samples']}")
    print(f"Checkpoint: {metrics['checkpoint']}")
    print()

    print("Main Metrics:")
    print(f"  Path ADE:  {metrics['path_ade_mean']:.2f}m ± {metrics['path_ade_std']:.2f}m (median: {metrics['path_ade_median']:.2f}m)")
    print(f"  FDE:       {metrics['fde_mean']:.2f}m ± {metrics['fde_std']:.2f}m (median: {metrics['fde_median']:.2f}m)")
    print(f"  Loss:      {metrics['loss_mean']:.4f}")
    print()

    print("Path Accuracy:")
    print(f"  PA@2m:  {metrics['pa_at_2m']:.1f}%")
    print(f"  PA@4m:  {metrics['pa_at_4m']:.1f}%")
    print(f"  PA@6m:  {metrics['pa_at_6m']:.1f}%")
    print()

    print("Comparison to CNN Baseline:")
    print(f"  CNN Baseline ADE: {metrics['cnn_baseline_ade']:.2f}m")
    print(f"  CNN Baseline FDE: {metrics['cnn_baseline_fde']:.2f}m")
    print()

    ade_diff = metrics['path_ade_mean'] - metrics['cnn_baseline_ade']
    fde_diff = metrics['fde_mean'] - metrics['cnn_baseline_fde']

    if metrics['beats_cnn_ade']:
        print(f"  ✓ VLA beats CNN on ADE by {-ade_diff:.2f}m")
    else:
        print(f"  ✗ VLA worse than CNN on ADE by {ade_diff:.2f}m")

    if metrics['beats_cnn_fde']:
        print(f"  ✓ VLA beats CNN on FDE by {-fde_diff:.2f}m")
    else:
        print(f"  ✗ VLA worse than CNN on FDE by {fde_diff:.2f}m")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLA model on Talk2Car-Trajectory")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--data_root", type=str,
                        default="/extra-volume-300gb/datasets/talk2car_trajectory/data",
                        help="Path to dataset root")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Dataset split to evaluate on")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loading workers")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples to evaluate (for quick testing)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file for results")
    parser.add_argument("--use_mlp_head", action="store_true",
                        help="Use MLP head instead of autoregressive GRU (default: GRU)")
    parser.add_argument("--gru_hidden_dim", type=int, default=256,
                        help="GRU hidden dimension")
    parser.add_argument("--num_gru_layers", type=int, default=2,
                        help="Number of GRU layers")

    args = parser.parse_args()

    # Run evaluation
    metrics, sample_results = evaluate(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        use_autoregressive=not args.use_mlp_head,
        gru_hidden_dim=args.gru_hidden_dim,
        num_gru_layers=args.num_gru_layers,
    )

    # Print results
    print_results(metrics)

    # Save results
    if args.output:
        output_path = args.output
    else:
        checkpoint_name = Path(args.checkpoint).stem
        output_path = f"eval_results_{checkpoint_name}_{args.split}.json"

    with open(output_path, "w") as f:
        json.dump({
            "metrics": metrics,
            "sample_results": sample_results[:100],  # Save first 100 samples
        }, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
