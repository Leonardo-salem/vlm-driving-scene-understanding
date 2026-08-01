"""
Sanity Check for the Data Leakage Fix

Verifies that:
1. New dataset does NOT include trajectory text in input_ids
2. Input sequence is shorter than old dataset
3. Forward pass works with new dataset
4. Hidden state shape is correct (batch, 2048)
5. Gradients flow correctly

Usage:
    python sanity_check_fix.py
"""

import torch
from transformers import AutoProcessor

from dataset_mlp import Talk2CarTrajectoryMLPDataset, collate_fn_mlp
from model_mlp import Qwen25VL_TrajectoryMLP


def main():
    print("=" * 60)
    print("SANITY CHECK: Data Leakage Fix")
    print("=" * 60)

    data_root = "/extra-volume-300gb/datasets/talk2car_trajectory/data"

    # Load processor
    print("\n[1] Loading processor...")
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        trust_remote_code=True
    )

    # =========================================================
    # CHECK 1: Compare input_ids length (old vs new dataset)
    # =========================================================
    print("\n[2] Comparing input_ids length (old vs new dataset)...")

    # Load old dataset (with trajectory text - for comparison only)
    from backup.dataset import Talk2CarTrajectoryTextDataset
    old_dataset = Talk2CarTrajectoryTextDataset(
        data_root=data_root,
        split="val",
        num_waypoints=20,
        processor=processor,
        use_ego_centric=True,
    )

    # Load new dataset (without trajectory text)
    new_dataset = Talk2CarTrajectoryMLPDataset(
        data_root=data_root,
        split="val",
        num_waypoints=20,
        processor=processor,
        use_ego_centric=True,
    )

    # Compare same sample
    old_sample = old_dataset[0]
    new_sample = new_dataset[0]

    old_len = old_sample["input_ids"].shape[0]
    new_len = new_sample["input_ids"].shape[0]

    print(f"  Old dataset input_ids length: {old_len}")
    print(f"  New dataset input_ids length: {new_len}")
    print(f"  Difference: {old_len - new_len} tokens (trajectory text removed)")

    assert new_len < old_len, f"FAILED: New dataset should have shorter input_ids!"
    print("  ✓ New dataset has shorter input_ids (no trajectory text)")

    # =========================================================
    # CHECK 2: Verify no trajectory text in new dataset
    # =========================================================
    print("\n[3] Verifying no trajectory text in new dataset...")

    # Decode tokens to check content
    old_text = processor.tokenizer.decode(old_sample["input_ids"])
    new_text = processor.tokenizer.decode(new_sample["input_ids"])

    # Trajectory text pattern (semicolon-separated coordinates)
    traj_pattern = "0.0"  # Trajectory always starts with coordinates like "0.05,0.03"

    # Count occurrences of coordinate patterns
    old_has_coords = old_text.count(";") > 10  # Trajectory has 19 semicolons
    new_has_coords = new_text.count(";") > 10

    print(f"  Old dataset has trajectory coords: {old_has_coords} (semicolons: {old_text.count(';')})")
    print(f"  New dataset has trajectory coords: {new_has_coords} (semicolons: {new_text.count(';')})")

    assert not new_has_coords, "FAILED: New dataset still contains trajectory text!"
    print("  ✓ New dataset does NOT contain trajectory text")

    # =========================================================
    # CHECK 3: Load model and test forward pass
    # =========================================================
    print("\n[4] Loading model (this takes ~30 seconds)...")

    model = Qwen25VL_TrajectoryMLP(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        num_waypoints=20,
        use_qlora=True,
        freeze_vlm=False,
    )
    device = next(model.parameters()).device

    print(f"  Model loaded on device: {device}")
    print(f"  VLM hidden size: {model.hidden_size}")

    assert model.hidden_size == 2048, f"FAILED: Expected hidden_size=2048, got {model.hidden_size}"
    print("  ✓ Hidden size is 2048")

    # =========================================================
    # CHECK 4: Forward pass with new dataset
    # =========================================================
    print("\n[5] Testing forward pass with new dataset...")

    # Prepare batch
    input_ids = new_sample["input_ids"].unsqueeze(0).to(device)
    attention_mask = new_sample["attention_mask"].unsqueeze(0).to(device)
    pixel_values = new_sample["pixel_values"].to(device, dtype=torch.bfloat16)
    image_grid_thw = new_sample.get("image_grid_thw")
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device)

    trajectory_gt = new_sample["trajectory_array"].unsqueeze(0).to(device)

    print(f"  input_ids shape: {input_ids.shape}")
    print(f"  pixel_values shape: {pixel_values.shape}")
    print(f"  trajectory_gt shape: {trajectory_gt.shape}")

    # Forward pass
    result = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        trajectory_gt=trajectory_gt,
    )

    print(f"  trajectory_pred shape: {result['trajectory_pred'].shape}")
    print(f"  hidden_state shape: {result['hidden_state'].shape}")
    print(f"  loss: {result['loss'].item():.4f}")

    assert result["trajectory_pred"].shape == (1, 20, 2), "FAILED: Wrong prediction shape!"
    assert result["hidden_state"].shape == (1, 2048), "FAILED: Wrong hidden state shape!"
    print("  ✓ Forward pass works correctly")

    # =========================================================
    # CHECK 5: Gradient flow
    # =========================================================
    print("\n[6] Testing gradient flow...")

    model.zero_grad()
    result["loss"].backward()

    # Check MLP gradients
    mlp_grad_norm = 0.0
    for param in model.trajectory_mlp.parameters():
        if param.grad is not None:
            mlp_grad_norm += param.grad.norm().item() ** 2
    mlp_grad_norm = mlp_grad_norm ** 0.5

    # Check VLM LoRA gradients
    vlm_grad_norm = 0.0
    for name, param in model.vlm.named_parameters():
        if param.requires_grad and param.grad is not None:
            vlm_grad_norm += param.grad.norm().item() ** 2
    vlm_grad_norm = vlm_grad_norm ** 0.5

    print(f"  MLP gradient norm: {mlp_grad_norm:.6f}")
    print(f"  VLM (LoRA) gradient norm: {vlm_grad_norm:.6f}")

    assert mlp_grad_norm > 0, "FAILED: No gradients in MLP!"
    assert vlm_grad_norm > 0, "FAILED: No gradients in VLM LoRA!"
    print("  ✓ Gradients flow correctly to both MLP and VLM")

    # =========================================================
    # CHECK 6: Collate function works
    # =========================================================
    print("\n[7] Testing collate function...")

    batch = [new_dataset[0], new_dataset[1]]
    collated = collate_fn_mlp(batch)

    print(f"  Batched input_ids shape: {collated['input_ids'].shape}")
    print(f"  Batched trajectory_arrays shape: {collated['trajectory_arrays'].shape}")

    assert collated["input_ids"].shape[0] == 2, "FAILED: Wrong batch size!"
    assert collated["trajectory_arrays"].shape == (2, 20, 2), "FAILED: Wrong trajectory shape!"
    print("  ✓ Collate function works correctly")

    # =========================================================
    # SUMMARY
    # =========================================================
    print("\n" + "=" * 60)
    print("ALL SANITY CHECKS PASSED!")
    print("=" * 60)
    print(f"""
Summary:
- Old dataset input_ids: {old_len} tokens (includes trajectory)
- New dataset input_ids: {new_len} tokens (prompt only)
- Tokens removed: {old_len - new_len} (trajectory text)
- Hidden state shape: (batch, 2048) ✓
- Forward pass: working ✓
- Gradient flow: MLP + VLM LoRA ✓

Ready to start training with the fixed dataset!

Command:
  python train_mlp.py --output_dir /extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed
""")


if __name__ == "__main__":
    main()
