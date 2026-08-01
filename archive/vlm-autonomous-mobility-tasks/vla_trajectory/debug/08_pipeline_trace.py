"""
Debug 8: Full Pipeline Trace

Purpose: Trace one sample through the entire model step by step

Method:
- Pick one sample with clear "turn right" command
- Print/save at each step:
  - Input images (save to file)
  - Full token sequence (decoded text)
  - Token positions: where are images? where is command?
  - Hidden states at layer 1, 14, 28 (early, middle, late)
  - Final hidden state (2048-dim) statistics
  - MLP layer-by-layer activations
  - Final 40 output values → reshape to 20 waypoints
- Save visualization comparing GT vs Pred trajectory
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory')

import torch
import numpy as np
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
import matplotlib.pyplot as plt
import re
import os

from dataset_mlp import Talk2CarTrajectoryMLPDataset
from model_mlp import TrajectoryMLP


def load_model(checkpoint_path):
    """Load the trained model."""
    print(f"Loading checkpoint: {checkpoint_path}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    lora_path = os.path.join(checkpoint_path, "vlm_lora")
    vlm = PeftModel.from_pretrained(base_vlm, lora_path)
    vlm.eval()

    mlp = TrajectoryMLP(hidden_size=2048, num_waypoints=20)
    mlp_path = os.path.join(checkpoint_path, "trajectory_mlp.pt")
    mlp.load_state_dict(torch.load(mlp_path, map_location="cpu"))

    device = next(vlm.parameters()).device
    mlp = mlp.to(device=device, dtype=torch.float32)
    mlp.eval()

    return vlm, mlp, device


def find_sample_with_keyword(dataset, keyword, max_search=1000):
    """Find a sample containing a specific keyword in command."""
    for idx in range(min(max_search, len(dataset))):
        sample = dataset[idx]
        if keyword.lower() in sample['command'].lower():
            return idx, sample
    return None, None


def main():
    print("=" * 60)
    print("DEBUG 8: Full Pipeline Trace")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    output_dir = "/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug"

    # Load model
    vlm, mlp, device = load_model(checkpoint)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True)

    # Load dataset
    dataset = Talk2CarTrajectoryMLPDataset(
        data_root="/extra-volume-300gb/datasets/talk2car_trajectory/data",
        split="val",
        num_waypoints=20,
        processor=None,
        use_ego_centric=True,
        normalize_range=100.0,
    )

    # Find a sample with "right" in command
    print("\nSearching for sample with 'right' in command...")
    idx, sample = find_sample_with_keyword(dataset, "right")

    if sample is None:
        print("No sample with 'right' found, using first sample")
        idx = 0
        sample = dataset[0]

    print(f"\nSelected sample index: {idx}")
    print(f"Command: \"{sample['command']}\"")

    # ========================================
    # STEP 1: Save Input Images
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 1: Input Images")
    print("=" * 60)

    frontal_img = sample["frontal_image"]
    topdown_img = sample["topdown_image"]

    print(f"Frontal image size: {frontal_img.size}")
    print(f"Topdown image size: {topdown_img.size}")

    # Save images
    frontal_path = os.path.join(output_dir, "08_frontal_image.png")
    topdown_path = os.path.join(output_dir, "08_topdown_image.png")
    frontal_img.save(frontal_path)
    topdown_img.save(topdown_path)
    print(f"Saved: {frontal_path}")
    print(f"Saved: {topdown_path}")

    # ========================================
    # STEP 2: Prepare Input and Tokenize
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 2: Input Preparation and Tokenization")
    print("=" * 60)

    system_msg = (
        "You are an autonomous driving trajectory predictor. "
        "Given images and a command, output the trajectory as coordinates."
    )
    user_text = (
        f"Frontal view and bird's-eye view of a driving scene.\n"
        f"Command: \"{sample['command']}\"\n"
        f"Predict the trajectory as 20 waypoints (x,y coordinates relative to ego vehicle):"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": [
            {"type": "image", "image": frontal_img},
            {"type": "image", "image": topdown_img},
            {"type": "text", "text": user_text}
        ]}
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print(f"\nFull prompt text (first 500 chars):")
    print(text[:500])
    print("...")

    inputs = processor(text=[text], images=[frontal_img, topdown_img], return_tensors="pt")

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    pixel_values = inputs["pixel_values"]
    image_grid_thw = inputs.get("image_grid_thw")

    print(f"\nTokenization results:")
    print(f"  input_ids shape: {input_ids.shape}")
    print(f"  attention_mask shape: {attention_mask.shape}")
    print(f"  pixel_values shape: {pixel_values.shape}")
    if image_grid_thw is not None:
        print(f"  image_grid_thw shape: {image_grid_thw.shape}")

    # Decode tokens
    tokens = processor.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    print(f"\nTotal tokens: {len(tokens)}")

    # Find special tokens
    print(f"\nFirst 20 tokens: {tokens[:20]}")
    print(f"Last 20 tokens: {tokens[-20:]}")

    # Look for image placeholder tokens
    img_token_count = sum(1 for t in tokens if t and '<|image_pad|>' in str(t))
    print(f"\nImage pad tokens: {img_token_count}")

    # Find command position
    for i, token in enumerate(tokens):
        if token and 'command' in str(token).lower():
            print(f"'command' found at position {i}")
            break

    # ========================================
    # STEP 3: VLM Forward Pass
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 3: VLM Forward Pass")
    print("=" * 60)

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    pixel_values = pixel_values.to(device, dtype=torch.bfloat16)
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device)

    with torch.no_grad():
        outputs = vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
        )

    # Analyze hidden states at different layers
    num_layers = len(outputs.hidden_states)
    print(f"\nNumber of hidden state layers: {num_layers}")

    # Layers to analyze: first, middle, last
    layers_to_analyze = [0, num_layers // 2, num_layers - 1]

    for layer_idx in layers_to_analyze:
        hidden = outputs.hidden_states[layer_idx][0]  # (seq_len, hidden_size)
        print(f"\nLayer {layer_idx} hidden states:")
        print(f"  Shape: {hidden.shape}")
        print(f"  Mean: {hidden.float().mean().item():.6f}")
        print(f"  Std:  {hidden.float().std().item():.6f}")
        print(f"  Min:  {hidden.float().min().item():.6f}")
        print(f"  Max:  {hidden.float().max().item():.6f}")

    # ========================================
    # STEP 4: Extract Final Hidden State
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 4: Final Hidden State Extraction")
    print("=" * 60)

    hidden = outputs.hidden_states[-1]  # Last layer
    last_pos = int(attention_mask.sum().item()) - 1
    final_hidden = hidden[0, last_pos, :].float()

    print(f"\nFinal hidden state (position {last_pos}):")
    print(f"  Shape: {final_hidden.shape}")
    print(f"  Mean: {final_hidden.mean().item():.6f}")
    print(f"  Std:  {final_hidden.std().item():.6f}")
    print(f"  Min:  {final_hidden.min().item():.6f}")
    print(f"  Max:  {final_hidden.max().item():.6f}")

    # Sparsity
    sparsity = (torch.abs(final_hidden) < 0.01).float().mean().item()
    print(f"  Sparsity (|x| < 0.01): {sparsity:.1%}")

    # Top activations
    top_indices = torch.argsort(torch.abs(final_hidden), descending=True)[:10]
    print(f"\nTop 10 activated dimensions:")
    for i, dim in enumerate(top_indices):
        print(f"  {i+1}. Dim {dim.item()}: {final_hidden[dim].item():.4f}")

    # ========================================
    # STEP 5: MLP Forward Pass
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 5: MLP Forward Pass")
    print("=" * 60)

    # Manual layer-by-layer pass
    x = final_hidden.unsqueeze(0)
    layer_outputs = []

    print("\nMLP architecture and activations:")

    # Track through each layer (actual structure: Linear-ReLU-Dropout pattern)
    layer_info = [
        ("Linear 2048→1024", mlp.mlp[0]),
        ("ReLU", mlp.mlp[1]),
        ("Dropout", mlp.mlp[2]),
        ("Linear 1024→512", mlp.mlp[3]),
        ("ReLU", mlp.mlp[4]),
        ("Dropout", mlp.mlp[5]),
        ("Linear 512→256", mlp.mlp[6]),
        ("ReLU", mlp.mlp[7]),
        ("Dropout", mlp.mlp[8]),
        ("Linear 256→40", mlp.mlp[9]),
    ]

    with torch.no_grad():
        for name, layer in layer_info:
            x = layer(x)
            print(f"\nAfter {name}:")
            print(f"  Shape: {x.shape}")
            print(f"  Mean: {x.mean().item():.6f}")
            print(f"  Std:  {x.std().item():.6f}")
            print(f"  Min:  {x.min().item():.6f}")
            print(f"  Max:  {x.max().item():.6f}")

            if "Linear" in name and "40" not in name:
                sparsity = (torch.abs(x) < 0.01).float().mean().item()
                print(f"  Sparsity: {sparsity:.1%}")

    # Final output
    pred_flat = x[0].cpu().numpy()
    pred_traj = pred_flat.reshape(20, 2)

    # ========================================
    # STEP 6: Compare GT vs Prediction
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 6: GT vs Prediction Comparison")
    print("=" * 60)

    gt_traj = sample["trajectory_array"].numpy()

    print("\nGround Truth Trajectory (20 waypoints):")
    print("  Waypoint  |    X      |    Y")
    print("  " + "-" * 35)
    for i, (x, y) in enumerate(gt_traj):
        print(f"  {i+1:2d}        | {x:8.4f}  | {y:8.4f}")

    print("\nPredicted Trajectory (20 waypoints):")
    print("  Waypoint  |    X      |    Y")
    print("  " + "-" * 35)
    for i, (x, y) in enumerate(pred_traj):
        print(f"  {i+1:2d}        | {x:8.4f}  | {y:8.4f}")

    # Metrics
    gt_length = np.sum(np.sqrt(np.sum(np.diff(gt_traj, axis=0)**2, axis=1)))
    pred_length = np.sum(np.sqrt(np.sum(np.diff(pred_traj, axis=0)**2, axis=1)))
    ade = np.mean(np.sqrt(np.sum((gt_traj - pred_traj)**2, axis=1)))
    fde = np.sqrt(np.sum((gt_traj[-1] - pred_traj[-1])**2))

    print(f"\nMetrics:")
    print(f"  GT trajectory length: {gt_length:.4f}")
    print(f"  Pred trajectory length: {pred_length:.4f}")
    print(f"  Length ratio: {pred_length / gt_length:.4f}")
    print(f"  ADE: {ade:.4f}")
    print(f"  FDE: {fde:.4f}")

    # Direction
    gt_y_end = gt_traj[-1, 1]
    pred_y_end = pred_traj[-1, 1]
    gt_dir = "left" if gt_y_end < -0.02 else ("right" if gt_y_end > 0.02 else "straight")
    pred_dir = "left" if pred_y_end < -0.02 else ("right" if pred_y_end > 0.02 else "straight")

    print(f"\nDirection:")
    print(f"  GT endpoint Y: {gt_y_end:.4f} → {gt_dir}")
    print(f"  Pred endpoint Y: {pred_y_end:.4f} → {pred_dir}")
    print(f"  Direction match: {'✓' if gt_dir == pred_dir else '✗'}")

    # ========================================
    # STEP 7: Save Visualization
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 7: Visualization")
    print("=" * 60)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: Input images
    ax = axes[0, 0]
    ax.imshow(np.array(frontal_img))
    ax.set_title('Frontal View')
    ax.axis('off')

    ax = axes[0, 1]
    ax.imshow(np.array(topdown_img))
    ax.set_title('Bird\'s Eye View')
    ax.axis('off')

    # Plot 2: GT vs Pred trajectory
    ax = axes[1, 0]
    ax.plot(gt_traj[:, 0], gt_traj[:, 1], 'g-o', linewidth=2, markersize=5, label='Ground Truth')
    ax.plot(pred_traj[:, 0], pred_traj[:, 1], 'r-x', linewidth=2, markersize=5, label='Prediction')
    ax.scatter(gt_traj[0, 0], gt_traj[0, 1], c='green', s=100, marker='s', zorder=5)
    ax.scatter(pred_traj[0, 0], pred_traj[0, 1], c='red', s=100, marker='s', zorder=5)
    ax.scatter(gt_traj[-1, 0], gt_traj[-1, 1], c='green', s=150, marker='*', zorder=5)
    ax.scatter(pred_traj[-1, 0], pred_traj[-1, 1], c='red', s=150, marker='*', zorder=5)
    ax.set_xlabel('X (forward)')
    ax.set_ylabel('Y (lateral)')
    ax.set_title(f'Trajectory Comparison\nCommand: "{sample["command"][:50]}..."')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_aspect('equal')

    # Plot 3: Final hidden state histogram
    ax = axes[1, 1]
    final_hidden_np = final_hidden.cpu().numpy()
    ax.hist(final_hidden_np, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='red', linestyle='--')
    ax.set_xlabel('Activation Value')
    ax.set_ylabel('Count')
    ax.set_title(f'Final Hidden State Distribution\n(2048 dims, mean={np.mean(final_hidden_np):.3f}, std={np.std(final_hidden_np):.3f})')

    plt.suptitle(f'Pipeline Trace for Sample {idx}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '08_pipeline_trace.png'), dpi=150)
    print(f"\nSaved: {output_dir}/08_pipeline_trace.png")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    print(f"\nCommand contains 'right' but:")
    print(f"  GT direction: {gt_dir}")
    print(f"  Pred direction: {pred_dir}")

    if gt_dir != pred_dir:
        print("\n⚠️  Model predicted WRONG direction!")
        print("   Despite the command containing a direction keyword,")
        print("   the model did not produce the correct trajectory direction.")
    else:
        print("\n✓ Model predicted correct direction for this sample.")


if __name__ == "__main__":
    main()
