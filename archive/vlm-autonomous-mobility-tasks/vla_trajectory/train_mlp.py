"""
Training Script for MLP Trajectory VLA - V2

Key differences from V1:
1. Added direction classification loss (left/straight/right)
2. Combined loss = MSE + direction_weight * CrossEntropy
3. Lowered MLP learning rate to 1e-4 (was 1e-3)
4. Uses LeakyReLU instead of ReLU in MLP

V2 FIXES (2026-02-04):
Based on debugging that found MLP collapsed to "average" trajectory:
- Direction loss explicitly forces model to learn direction
- Lower MLP LR prevents weight collapse
- LeakyReLU preserves negative signal (ReLU was killing 99%)

IMPORTANT: Uses Talk2CarTrajectoryMLPDataset which does NOT include
trajectory text in the input tokens.
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoProcessor
from tqdm import tqdm
import numpy as np

from dataset_mlp import Talk2CarTrajectoryMLPDataset, collate_fn_mlp
from model_mlp import Qwen25VL_TrajectoryMLP, compute_ade, compute_fde, classify_direction


def parse_args():
    parser = argparse.ArgumentParser(description="Train MLP Trajectory VLA")

    # Data
    parser.add_argument("--data_root", type=str,
                        default="/extra-volume-300gb/datasets/talk2car_trajectory/data")
    parser.add_argument("--num_waypoints", type=int, default=20)
    parser.add_argument("--normalize_range", type=float, default=100.0)

    # Model
    parser.add_argument("--model_name", type=str,
                        default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--use_qlora", action="store_true", default=True)
    parser.add_argument("--freeze_vlm", action="store_true", default=False,
                        help="Freeze VLM completely, only train MLP")

    # MLP head
    parser.add_argument("--mlp_hidden_dims", type=str, default="1024,512,256",
                        help="Comma-separated hidden dimensions for MLP")
    parser.add_argument("--mlp_dropout", type=float, default=0.1)
    parser.add_argument("--direction_weight", type=float, default=0.5,
                        help="Weight for direction classification loss (V2 fix)")

    # Training
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--mlp_lr", type=float, default=1e-4,
                        help="Learning rate for MLP head (lowered from 1e-3 in V2)")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)

    # Output
    parser.add_argument("--output_dir", type=str,
                        default="./outputs/qwen25vl-trajectory-mlp")
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--log_every", type=int, default=10)

    # Other
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def setup_logging(output_dir: str):
    """Setup logging directory."""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "train.log")
    return log_file


def log_message(message: str, log_file: str = None):
    """Log to console and file."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{timestamp}] {message}")
    if log_file:
        with open(log_file, "a") as f:
            f.write(f"[{timestamp}] {message}\n")


def evaluate(
    model,
    dataloader,
    device,
    normalize_range: float = 100.0,
    max_samples: int = 100,
):
    """
    Evaluate model by computing ADE/FDE and direction accuracy.

    V2: Also computes direction classification accuracy.
    """
    model.eval()

    all_ade = []
    all_fde = []
    direction_correct = 0
    direction_total = 0
    total = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating", leave=False)):
            if total >= max_samples:
                break

            batch_size = batch["input_ids"].shape[0]

            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)

            trajectory_gt = batch["trajectory_arrays"].to(device)  # (batch, 20, 2) normalized
            gt_arrays = trajectory_gt.cpu().numpy()

            # Forward pass
            result = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

            # Get predictions
            pred_arrays = result["trajectory_pred"].cpu().numpy()  # (batch, 20, 2) normalized
            direction_logits = result["direction_logits"]  # (batch, 3)

            # Compute direction accuracy
            direction_pred = direction_logits.argmax(dim=1)
            direction_labels = classify_direction(trajectory_gt)
            direction_correct += (direction_pred == direction_labels).sum().item()
            direction_total += batch_size

            # Compute metrics for each sample
            for i in range(batch_size):
                if total >= max_samples:
                    break

                # Convert to meters
                pred_meters = pred_arrays[i] * normalize_range
                gt_meters = gt_arrays[i] * normalize_range

                ade = compute_ade(pred_meters, gt_meters)
                fde = compute_fde(pred_meters, gt_meters)

                all_ade.append(ade)
                all_fde.append(fde)
                total += 1

    model.train()

    return {
        "ade": np.mean(all_ade),
        "fde": np.mean(all_fde),
        "direction_accuracy": direction_correct / max(direction_total, 1),
        "num_samples": total,
    }


def train(args):
    """Main training function."""
    # Setup
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_file = setup_logging(args.output_dir)

    log_message("=" * 60, log_file)
    log_message("MLP Trajectory VLA Training", log_file)
    log_message("=" * 60, log_file)
    log_message(f"Config: {vars(args)}", log_file)

    # Load processor
    log_message("Loading processor...", log_file)
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)

    # Load datasets
    log_message("Loading datasets...", log_file)
    train_dataset = Talk2CarTrajectoryMLPDataset(
        data_root=args.data_root,
        split="train",
        num_waypoints=args.num_waypoints,
        processor=processor,
        use_ego_centric=True,
        normalize_range=args.normalize_range,
    )

    val_dataset = Talk2CarTrajectoryMLPDataset(
        data_root=args.data_root,
        split="val",
        num_waypoints=args.num_waypoints,
        processor=processor,
        use_ego_centric=True,
        normalize_range=args.normalize_range,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn_mlp,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,  # Can use larger batch for eval with MLP
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_mlp,
        pin_memory=True,
    )

    log_message(f"Train samples: {len(train_dataset)}", log_file)
    log_message(f"Val samples: {len(val_dataset)}", log_file)

    # Parse MLP hidden dims
    mlp_hidden_dims = [int(x) for x in args.mlp_hidden_dims.split(",")]

    # Load model
    log_message("Loading model...", log_file)
    model = Qwen25VL_TrajectoryMLP(
        model_name=args.model_name,
        num_waypoints=args.num_waypoints,
        mlp_hidden_dims=mlp_hidden_dims,
        mlp_dropout=args.mlp_dropout,
        use_qlora=args.use_qlora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        freeze_vlm=args.freeze_vlm,
        direction_weight=args.direction_weight,
    )
    log_message(f"Direction loss weight: {args.direction_weight}", log_file)

    # Optimizer with different LR for MLP vs VLM
    # MLP should have higher LR since it's randomly initialized
    vlm_params = []
    mlp_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if "trajectory_mlp" in name:
                mlp_params.append(param)
            else:
                vlm_params.append(param)

    log_message(f"VLM trainable params: {sum(p.numel() for p in vlm_params):,}", log_file)
    log_message(f"MLP trainable params: {sum(p.numel() for p in mlp_params):,}", log_file)

    optimizer = AdamW([
        {"params": vlm_params, "lr": args.lr},
        {"params": mlp_params, "lr": args.mlp_lr},
    ], weight_decay=args.weight_decay)

    # Scheduler
    total_steps = len(train_loader) * args.epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    # Training loop
    log_message(f"\nStarting training for {args.epochs} epochs...", log_file)
    log_message(f"Total optimization steps: {total_steps}", log_file)
    log_message(f"VLM LR: {args.lr}, MLP LR: {args.mlp_lr}", log_file)

    model.train()
    global_step = 0
    best_ade = float('inf')
    running_loss = 0

    for epoch in range(args.epochs):
        epoch_loss = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            trajectory_gt = batch["trajectory_arrays"].to(device)  # (batch, 20, 2)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)

            # Forward pass with MSE loss
            result = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                trajectory_gt=trajectory_gt,
            )

            loss = result["loss"] / args.gradient_accumulation_steps

            # Backward
            loss.backward()

            running_loss += loss.item()
            epoch_loss += loss.item() * args.gradient_accumulation_steps
            num_batches += 1

            # Optimizer step
            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                # Log
                if global_step % args.log_every == 0:
                    avg_loss = running_loss / args.log_every
                    vlm_lr = optimizer.param_groups[0]['lr']
                    mlp_lr = optimizer.param_groups[1]['lr']
                    pbar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "vlm_lr": f"{vlm_lr:.2e}",
                        "mlp_lr": f"{mlp_lr:.2e}"
                    })
                    running_loss = 0

                # Evaluate
                if global_step % args.eval_every == 0:
                    metrics = evaluate(
                        model, val_loader, device,
                        normalize_range=args.normalize_range,
                        max_samples=100,
                    )

                    log_message(
                        f"Step {global_step} - Val ADE: {metrics['ade']:.2f}m, "
                        f"FDE: {metrics['fde']:.2f}m, "
                        f"Dir Acc: {metrics['direction_accuracy']:.1%}",
                        log_file
                    )

                    # Save best
                    if metrics['ade'] < best_ade:
                        best_ade = metrics['ade']
                        save_path = os.path.join(args.output_dir, "best_model")
                        model.save_pretrained(save_path)

                        # Also save full checkpoint
                        torch.save({
                            "epoch": epoch,
                            "global_step": global_step,
                            "best_ade": best_ade,
                            "metrics": metrics,
                        }, os.path.join(args.output_dir, "best_checkpoint.pt"))

                        log_message(f"New best model! ADE: {best_ade:.2f}m", log_file)

                # Save checkpoint
                if global_step % args.save_every == 0:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    model.save_pretrained(save_path)
                    log_message(f"Saved checkpoint at step {global_step}", log_file)

        # End of epoch
        avg_epoch_loss = epoch_loss / num_batches
        log_message(f"Epoch {epoch+1} - Avg Loss: {avg_epoch_loss:.6f}", log_file)

        # Full validation at end of epoch
        metrics = evaluate(
            model, val_loader, device,
            normalize_range=args.normalize_range,
            max_samples=500,
        )
        log_message(
            f"Epoch {epoch+1} - Val ADE: {metrics['ade']:.2f}m, "
            f"FDE: {metrics['fde']:.2f}m, "
            f"Dir Acc: {metrics['direction_accuracy']:.1%}",
            log_file
        )

    # Final save
    save_path = os.path.join(args.output_dir, "final_model")
    model.save_pretrained(save_path)
    log_message(f"\nTraining complete! Best ADE: {best_ade:.2f}m", log_file)

    # Compare to baseline
    log_message("\n" + "=" * 60, log_file)
    log_message("Comparison to Baselines:", log_file)
    log_message("=" * 60, log_file)
    log_message(f"  CNN Baseline ADE: 5.01m, FDE: 8.46m", log_file)
    log_message(f"  Text-based VLA ADE: 7.31m, FDE: 14.40m (but outputs identical trajectories!)", log_file)
    log_message(f"  MLP VLA (ours) ADE: {best_ade:.2f}m", log_file)


if __name__ == "__main__":
    args = parse_args()
    train(args)
