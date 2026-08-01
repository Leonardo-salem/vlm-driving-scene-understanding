"""
Training script for Talk2Car-Trajectory VLA model.

Fine-tunes Qwen2.5-VL-3B with LoRA for trajectory prediction.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoProcessor
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tasks.vla_talk2car.dataset import Talk2CarTrajectoryDataset, collate_fn
from tasks.vla_talk2car.model import Qwen25VL_VLA, compute_ade, compute_fde


def parse_args():
    parser = argparse.ArgumentParser(description="Train VLA model on Talk2Car-Trajectory")

    # Data
    parser.add_argument("--data_root", type=str,
                        default="/extra-volume-300gb/datasets/talk2car_trajectory/data",
                        help="Path to dataset root")
    parser.add_argument("--num_waypoints", type=int, default=20,
                        help="Number of trajectory waypoints")
    parser.add_argument("--no_frontal", action="store_true",
                        help="Disable frontal images")
    parser.add_argument("--no_top_down", action="store_true",
                        help="Disable top-down images")

    # Model
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct",
                        help="Base VLM model")
    parser.add_argument("--lora_r", type=int, default=64,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=128,
                        help="LoRA alpha")
    parser.add_argument("--unfreeze_vision", action="store_true",
                        help="Unfreeze vision encoder (default: frozen)")
    parser.add_argument("--use_mlp_head", action="store_true",
                        help="Use MLP head instead of autoregressive GRU (default: GRU)")
    parser.add_argument("--gru_hidden_dim", type=int, default=256,
                        help="GRU hidden dimension for autoregressive head")
    parser.add_argument("--num_gru_layers", type=int, default=2,
                        help="Number of GRU layers")
    parser.add_argument("--teacher_forcing_ratio", type=float, default=0.5,
                        help="Initial teacher forcing ratio (will decay with scheduled sampling)")
    parser.add_argument("--tf_decay", action="store_true",
                        help="Enable scheduled sampling (decay teacher forcing from 1.0 to 0.1)")
    parser.add_argument("--length_loss_weight", type=float, default=1.0,
                        help="Weight for trajectory length loss")
    parser.add_argument("--endpoint_weight", type=float, default=1.0,
                        help="Weight for endpoint/destination loss")

    # Training
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="Max gradient norm for clipping")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio")

    # Output
    parser.add_argument("--output_dir", type=str,
                        default="/extra-volume-300gb/models/qwen25vl-3b-vla-talk2car",
                        help="Output directory")
    parser.add_argument("--save_every", type=int, default=500,
                        help="Save checkpoint every N steps")
    parser.add_argument("--eval_every", type=int, default=500,
                        help="Evaluate every N steps")
    parser.add_argument("--log_every", type=int, default=10,
                        help="Log every N steps")

    # Other
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")

    return parser.parse_args()


def setup_logging(output_dir: str):
    """Setup logging to file and console."""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "train.log")
    return log_file


def log_message(message: str, log_file: str = None):
    """Log message to console and file."""
    print(message)
    if log_file:
        with open(log_file, "a") as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")


def evaluate(model, dataloader, device, log_file=None, length_loss_weight=0.5, endpoint_weight=1.0):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0
    total_ade = 0
    total_fde = 0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)
            trajectories = batch["trajectories"].to(device)

            # Forward pass (no teacher forcing during evaluation)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

            pred_trajectory = outputs["trajectory"]

            # Compute metrics
            loss = model.compute_loss(
                pred_trajectory, trajectories,
                length_weight=length_loss_weight,
                endpoint_weight=endpoint_weight,
            )
            ade = compute_ade(pred_trajectory, trajectories)
            fde = compute_fde(pred_trajectory, trajectories)

            total_loss += loss.item()
            total_ade += ade.item()
            total_fde += fde.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    avg_ade = total_ade / num_batches
    avg_fde = total_fde / num_batches

    model.train()
    return avg_loss, avg_ade, avg_fde


def train(args):
    """Main training function."""
    # Setup
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_file = setup_logging(args.output_dir)

    log_message("=" * 60, log_file)
    log_message("Talk2Car-Trajectory VLA Training", log_file)
    log_message("=" * 60, log_file)
    log_message(f"Args: {vars(args)}", log_file)

    # Load processor
    log_message("Loading processor...", log_file)
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)

    # Load datasets
    log_message("Loading datasets...", log_file)
    train_dataset = Talk2CarTrajectoryDataset(
        data_root=args.data_root,
        split="train",
        num_waypoints=args.num_waypoints,
        processor=processor,
        unrolled=True,
        use_frontal=not args.no_frontal,
        use_top_down=not args.no_top_down,
    )

    val_dataset = Talk2CarTrajectoryDataset(
        data_root=args.data_root,
        split="val",
        num_waypoints=args.num_waypoints,
        processor=processor,
        unrolled=True,
        use_frontal=not args.no_frontal,
        use_top_down=not args.no_top_down,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    log_message(f"Train samples: {len(train_dataset)}", log_file)
    log_message(f"Val samples: {len(val_dataset)}", log_file)

    # Load model
    log_message("Loading model...", log_file)
    model = Qwen25VL_VLA(
        model_name=args.model_name,
        num_waypoints=args.num_waypoints,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        freeze_vision=not args.unfreeze_vision,
        use_autoregressive=not args.use_mlp_head,
        gru_hidden_dim=args.gru_hidden_dim,
        num_gru_layers=args.num_gru_layers,
    )
    model = model.to(device)

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Scheduler
    total_steps = len(train_loader) * args.epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)

    # Resume if specified
    start_epoch = 0
    global_step = 0
    best_ade = float("inf")

    if args.resume:
        log_message(f"Resuming from {args.resume}", log_file)
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]
        best_ade = checkpoint.get("best_ade", float("inf"))

    # Training loop
    log_message(f"\nStarting training for {args.epochs} epochs...", log_file)
    log_message(f"Total steps: {total_steps}", log_file)

    model.train()
    running_loss = 0

    for epoch in range(start_epoch, args.epochs):
        epoch_loss = 0
        epoch_ade = 0
        epoch_fde = 0
        num_batches = 0

        # FIX #5: Scheduled sampling - decay teacher forcing over epochs
        if args.tf_decay:
            # Decay from 1.0 to 0.1 over training
            current_tf_ratio = max(0.1, 1.0 - (epoch / args.epochs) * 0.9)
        else:
            current_tf_ratio = args.teacher_forcing_ratio

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)
            trajectories = batch["trajectories"].to(device)

            # Forward pass (with teacher forcing for autoregressive head)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                gt_trajectory=trajectories,
                teacher_forcing_ratio=current_tf_ratio,
            )

            pred_trajectory = outputs["trajectory"]

            # Compute loss (with length and endpoint loss)
            loss = model.compute_loss(
                pred_trajectory, trajectories,
                length_weight=args.length_loss_weight,
                endpoint_weight=args.endpoint_weight,
            )
            loss = loss / args.gradient_accumulation_steps

            # Backward pass
            loss.backward()

            running_loss += loss.item()
            epoch_loss += loss.item() * args.gradient_accumulation_steps

            # Compute metrics for logging
            with torch.no_grad():
                ade = compute_ade(pred_trajectory, trajectories)
                fde = compute_fde(pred_trajectory, trajectories)
                epoch_ade += ade.item()
                epoch_fde += fde.item()
                num_batches += 1

            # Optimizer step
            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

                if global_step >= warmup_steps:
                    scheduler.step()

                global_step += 1

                # Log
                if global_step % args.log_every == 0:
                    avg_loss = running_loss / args.log_every
                    pbar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "ade": f"{ade.item():.2f}m",
                        "fde": f"{fde.item():.2f}m",
                        "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                    })
                    running_loss = 0

                # Evaluate
                if global_step % args.eval_every == 0:
                    val_loss, val_ade, val_fde = evaluate(model, val_loader, device, log_file, args.length_loss_weight, args.endpoint_weight)
                    log_message(
                        f"Step {global_step} - Val Loss: {val_loss:.4f}, Val ADE: {val_ade:.2f}m, Val FDE: {val_fde:.2f}m",
                        log_file
                    )

                    # Save best model
                    if val_ade < best_ade:
                        best_ade = val_ade
                        save_path = os.path.join(args.output_dir, "best_model.pt")
                        torch.save({
                            "epoch": epoch,
                            "global_step": global_step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_ade": best_ade,
                            "val_fde": val_fde,
                        }, save_path)
                        log_message(f"Saved best model with ADE: {best_ade:.2f}m", log_file)

                # Save checkpoint
                if global_step % args.save_every == 0:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}.pt")
                    torch.save({
                        "epoch": epoch,
                        "global_step": global_step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_ade": best_ade,
                    }, save_path)
                    log_message(f"Saved checkpoint at step {global_step}", log_file)

        # End of epoch
        avg_epoch_loss = epoch_loss / num_batches
        avg_epoch_ade = epoch_ade / num_batches
        avg_epoch_fde = epoch_fde / num_batches

        log_message(
            f"Epoch {epoch+1} - Train Loss: {avg_epoch_loss:.4f}, Train ADE: {avg_epoch_ade:.2f}m, Train FDE: {avg_epoch_fde:.2f}m",
            log_file
        )

        # Validation at end of epoch
        val_loss, val_ade, val_fde = evaluate(model, val_loader, device, log_file, args.length_loss_weight, args.endpoint_weight)
        log_message(
            f"Epoch {epoch+1} - Val Loss: {val_loss:.4f}, Val ADE: {val_ade:.2f}m, Val FDE: {val_fde:.2f}m",
            log_file
        )

        # Save epoch checkpoint
        save_path = os.path.join(args.output_dir, f"epoch-{epoch+1}.pt")
        torch.save({
            "epoch": epoch + 1,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_ade": best_ade,
            "val_ade": val_ade,
            "val_fde": val_fde,
        }, save_path)

    log_message(f"\nTraining complete! Best ADE: {best_ade:.2f}m", log_file)

    # Save final model
    save_path = os.path.join(args.output_dir, "final_model.pt")
    torch.save({
        "epoch": args.epochs,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "best_ade": best_ade,
    }, save_path)


if __name__ == "__main__":
    args = parse_args()
    train(args)
