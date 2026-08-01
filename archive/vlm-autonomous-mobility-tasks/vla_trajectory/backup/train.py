"""
Training Script for Text-Based Trajectory VLA

Simple training loop:
1. Load images + command
2. Model generates trajectory as text
3. Cross-entropy loss on trajectory tokens
4. No special action loss - just language modeling!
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

from dataset import Talk2CarTrajectoryTextDataset, collate_fn, parse_trajectory_text
from model import Qwen25VL_TextTrajectory, compute_ade, compute_fde


def parse_args():
    parser = argparse.ArgumentParser(description="Train Text-Based Trajectory VLA")
    
    # Data
    parser.add_argument("--data_root", type=str,
                        default="/extra-volume-300gb/datasets/talk2car_trajectory/data")
    parser.add_argument("--num_waypoints", type=int, default=20)
    
    # Model (matching object_referral setup)
    parser.add_argument("--model_name", type=str,
                        default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--use_qlora", action="store_true", default=True)

    # Training (matching object_referral setup)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)  # Matching object_referral LR
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    
    # Output
    parser.add_argument("--output_dir", type=str,
                        default="./outputs/qwen25vl-trajectory-text")
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=50)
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
    processor, 
    device, 
    normalize_range: float = 100.0,
    max_samples: int = 100,
):
    """
    Evaluate model by generating trajectories and computing metrics.
    """
    model.eval()
    
    all_ade = []
    all_fde = []
    parse_success = 0
    total = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating", leave=False)):
            if total >= max_samples:
                break
            
            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)
            
            gt_arrays = batch["trajectory_arrays"].numpy()  # (batch, 20, 2) normalized
            
            # Generate for each sample (need to handle prompt extraction)
            # For simplicity, we'll use the labels to find where prompt ends
            labels = batch["labels"]
            
            for i in range(input_ids.shape[0]):
                if total >= max_samples:
                    break
                
                # Find prompt length (where labels become != -100)
                prompt_mask = labels[i] == -100
                prompt_len = prompt_mask.sum().item()
                
                # Get prompt only
                prompt_ids = input_ids[i:i+1, :prompt_len]
                prompt_mask_i = attention_mask[i:i+1, :prompt_len]
                
                # Get pixel values for this sample (2 images per sample)
                # This is tricky - pixel_values are concatenated
                # For now, use the full batch pixel values (works for batch_size=1)
                pv_i = pixel_values
                igthw_i = image_grid_thw
                
                # Generate
                try:
                    outputs = model.generate_trajectory(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask_i,
                        pixel_values=pv_i,
                        image_grid_thw=igthw_i,
                        max_new_tokens=200,
                        do_sample=False,
                    )
                    
                    # Decode generated text
                    generated_ids = outputs[0, prompt_len:]
                    generated_text = processor.decode(generated_ids, skip_special_tokens=True)
                    
                    # Parse trajectory
                    pred_meters = parse_trajectory_text(
                        generated_text,
                        num_waypoints=20,
                        normalize_range=normalize_range
                    )
                    
                    # GT in meters
                    gt_meters = gt_arrays[i] * normalize_range
                    
                    if pred_meters is not None:
                        parse_success += 1
                        ade = compute_ade(pred_meters, gt_meters)
                        fde = compute_fde(pred_meters, gt_meters)
                    else:
                        ade = 100.0
                        fde = 100.0
                    
                    all_ade.append(ade)
                    all_fde.append(fde)
                    
                except Exception as e:
                    print(f"Generation error: {e}")
                    all_ade.append(100.0)
                    all_fde.append(100.0)
                
                total += 1
    
    model.train()
    
    return {
        "ade": np.mean(all_ade),
        "fde": np.mean(all_fde),
        "parse_success_rate": parse_success / max(1, total),
        "num_samples": total,
    }


def train(args):
    """Main training function."""
    # Setup
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_file = setup_logging(args.output_dir)
    
    log_message("=" * 60, log_file)
    log_message("Text-Based Trajectory VLA Training", log_file)
    log_message("=" * 60, log_file)
    log_message(f"Config: {vars(args)}", log_file)
    
    # Load processor
    log_message("Loading processor...", log_file)
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    
    # Load datasets
    log_message("Loading datasets...", log_file)
    train_dataset = Talk2CarTrajectoryTextDataset(
        data_root=args.data_root,
        split="train",
        num_waypoints=args.num_waypoints,
        processor=processor,
        use_ego_centric=True,
    )
    
    val_dataset = Talk2CarTrajectoryTextDataset(
        data_root=args.data_root,
        split="val",
        num_waypoints=args.num_waypoints,
        processor=processor,
        use_ego_centric=True,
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
        batch_size=1,  # Batch size 1 for generation
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    log_message(f"Train samples: {len(train_dataset)}", log_file)
    log_message(f"Val samples: {len(val_dataset)}", log_file)
    
    # Load model (matching object_referral setup - QLoRA, no vision freezing)
    log_message("Loading model...", log_file)
    model = Qwen25VL_TextTrajectory(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_qlora=args.use_qlora,
    )
    # Note: With QLoRA, model is already on device (device_map handled by BitsAndBytes)
    if not args.use_qlora:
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
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    
    # Training loop
    log_message(f"\nStarting training for {args.epochs} epochs...", log_file)
    log_message(f"Total optimization steps: {total_steps}", log_file)
    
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
            labels = batch["labels"].to(device)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                labels=labels,
                image_grid_thw=image_grid_thw,
            )
            
            loss = outputs["loss"] / args.gradient_accumulation_steps
            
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
                    lr = optimizer.param_groups[0]['lr']
                    pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{lr:.2e}"})
                    running_loss = 0
                
                # Evaluate
                if global_step % args.eval_every == 0:
                    metrics = evaluate(
                        model, val_loader, processor, device,
                        normalize_range=100.0,
                        max_samples=50,  # Quick eval
                    )
                    
                    log_message(
                        f"Step {global_step} - Val ADE: {metrics['ade']:.2f}m, "
                        f"FDE: {metrics['fde']:.2f}m, "
                        f"Parse: {metrics['parse_success_rate']:.1%}",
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
        log_message(f"Epoch {epoch+1} - Avg Loss: {avg_epoch_loss:.4f}", log_file)
        
        # Full validation at end of epoch
        metrics = evaluate(
            model, val_loader, processor, device,
            normalize_range=100.0,
            max_samples=200,
        )
        log_message(
            f"Epoch {epoch+1} - Val ADE: {metrics['ade']:.2f}m, "
            f"FDE: {metrics['fde']:.2f}m, "
            f"Parse: {metrics['parse_success_rate']:.1%}",
            log_file
        )
    
    # Final save
    save_path = os.path.join(args.output_dir, "final_model")
    model.save_pretrained(save_path)
    log_message(f"\nTraining complete! Best ADE: {best_ade:.2f}m", log_file)
    
    # Compare to baseline
    log_message("\nComparison to CNN Baseline:", log_file)
    log_message(f"  CNN Baseline ADE: 5.01m", log_file)
    log_message(f"  CNN Baseline FDE: 8.46m", log_file)
    log_message(f"  Our Best ADE: {best_ade:.2f}m", log_file)


if __name__ == "__main__":
    args = parse_args()
    train(args)
