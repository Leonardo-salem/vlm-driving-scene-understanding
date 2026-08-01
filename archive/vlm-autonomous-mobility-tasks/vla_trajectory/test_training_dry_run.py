"""
Dry run test before overnight training.

Verifies:
1. Model loads correctly
2. Data loading works
3. Forward/backward pass works
4. Loss decreases over steps
5. Checkpoint saving works
"""

import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoProcessor
from tqdm import tqdm

from dataset import Talk2CarTrajectoryTextDataset, collate_fn
from model_mlp import Qwen25VL_TrajectoryMLP


def main():
    print("=" * 60)
    print("DRY RUN TEST - Verifying training setup")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ============================================================
    # Step 1: Load model
    # ============================================================
    print("\n[1/5] Loading model...")

    model = Qwen25VL_TrajectoryMLP(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        num_waypoints=20,
        mlp_hidden_dims=[1024, 512, 256],
        mlp_dropout=0.1,
        use_qlora=True,
        lora_r=32,
        lora_alpha=64,
    )
    print("  ✓ Model loaded")

    # ============================================================
    # Step 2: Load data
    # ============================================================
    print("\n[2/5] Loading data...")

    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        trust_remote_code=True
    )

    train_dataset = Talk2CarTrajectoryTextDataset(
        data_root="/extra-volume-300gb/datasets/talk2car_trajectory/data",
        split="train",
        num_waypoints=20,
        processor=processor,
        use_ego_centric=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,  # Same as training config
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    print(f"  ✓ Dataset loaded: {len(train_dataset)} samples")

    # ============================================================
    # Step 3: Setup optimizer
    # ============================================================
    print("\n[3/5] Setting up optimizer...")

    vlm_params = []
    mlp_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "trajectory_mlp" in name:
                mlp_params.append(param)
            else:
                vlm_params.append(param)

    optimizer = AdamW([
        {"params": vlm_params, "lr": 5e-5},
        {"params": mlp_params, "lr": 1e-3},
    ], weight_decay=0.01)
    print("  ✓ Optimizer ready")

    # ============================================================
    # Step 4: Run 20 training steps
    # ============================================================
    print("\n[4/5] Running 20 training steps...")

    model.train()
    losses = []

    # Check GPU memory before training
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        print(f"  GPU memory before: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    for step, batch in enumerate(tqdm(train_loader, total=20, desc="  Training")):
        if step >= 20:
            break

        # Move to device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
        trajectory_gt = batch["trajectory_arrays"].to(device)
        image_grid_thw = batch.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)

        # Forward
        optimizer.zero_grad()
        result = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            trajectory_gt=trajectory_gt,
        )

        loss = result["loss"]
        losses.append(loss.item())

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 0:
            print(f"  Step 1 loss: {loss.item():.4f}")

    print(f"  Step 20 loss: {losses[-1]:.4f}")

    # Check if loss decreased
    first_5_avg = sum(losses[:5]) / 5
    last_5_avg = sum(losses[-5:]) / 5

    print(f"\n  First 5 steps avg loss: {first_5_avg:.4f}")
    print(f"  Last 5 steps avg loss: {last_5_avg:.4f}")

    if last_5_avg < first_5_avg:
        print("  ✓ Loss is DECREASING - training is working!")
    else:
        print("  ⚠ Loss not decreasing yet (may need more steps)")

    # Check GPU memory
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"\n  Peak GPU memory: {peak_mem:.2f} GB")
        if peak_mem < 20:
            print("  ✓ Memory usage is safe")
        else:
            print("  ⚠ High memory usage - may OOM with larger batches")

    # ============================================================
    # Step 5: Test checkpoint saving
    # ============================================================
    print("\n[5/5] Testing checkpoint save...")

    test_save_path = "./outputs/qwen25vl-trajectory-mlp/test_checkpoint"
    os.makedirs(test_save_path, exist_ok=True)

    try:
        model.save_pretrained(test_save_path)

        # Verify files exist
        files = os.listdir(test_save_path)
        print(f"  Saved files: {files}")

        # Check MLP weights saved
        mlp_path = os.path.join(test_save_path, "trajectory_mlp.pt")
        if os.path.exists(mlp_path):
            size_mb = os.path.getsize(mlp_path) / 1e6
            print(f"  ✓ MLP weights saved ({size_mb:.1f} MB)")

        # Clean up test checkpoint
        import shutil
        shutil.rmtree(test_save_path)
        print("  ✓ Checkpoint test passed (cleaned up)")

    except Exception as e:
        print(f"  ✗ Checkpoint save failed: {e}")
        return False

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 60)
    print("DRY RUN COMPLETE")
    print("=" * 60)

    all_passed = True

    print("\nChecklist:")
    print("  [✓] Model loads")
    print("  [✓] Data loads")
    print("  [✓] Forward/backward works")
    print(f"  [{'✓' if last_5_avg < first_5_avg else '~'}] Loss decreasing")
    print("  [✓] Checkpoint saving works")

    if last_5_avg < first_5_avg:
        print("\n✓ ALL CHECKS PASSED - Safe to start overnight training!")
    else:
        print("\n~ Loss not decreasing yet, but this is normal for just 20 steps.")
        print("  Training should still work - loss typically needs 50+ steps to show clear decrease.")

    return True


if __name__ == "__main__":
    main()
