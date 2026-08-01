"""
Debug 7: Trajectory Length Analysis

Purpose: WHY are predicted trajectories shorter?

Method:
- For 200 samples, compute:
  - GT trajectory length (sum of segment distances)
  - Pred trajectory length
  - Length ratio (pred/gt)
- Group by:
  - Command type (left/right/straight)
  - GT trajectory length (short/medium/long)
- Find patterns:
  - Is it always short? Or only for long GT trajectories?
  - Is shortness correlated with command type?
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory')

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
import matplotlib.pyplot as plt
import re

from dataset_mlp import Talk2CarTrajectoryMLPDataset
from model_mlp import TrajectoryMLP


def compute_trajectory_length(trajectory):
    """Compute total trajectory length (sum of segment distances)."""
    diffs = np.diff(trajectory, axis=0)
    segment_lengths = np.sqrt(np.sum(diffs ** 2, axis=1))
    return np.sum(segment_lengths)


def classify_direction(trajectory, threshold=0.02):
    """Classify trajectory direction based on Y endpoint."""
    y_end = trajectory[-1, 1]
    if y_end < -threshold:
        return 'left'
    elif y_end > threshold:
        return 'right'
    else:
        return 'straight'


def classify_command_keyword(command):
    """Classify command by keyword."""
    command_lower = command.lower()
    if re.search(r'\bleft\b', command_lower):
        return 'left'
    elif re.search(r'\bright\b', command_lower):
        return 'right'
    elif re.search(r'\b(straight|forward|ahead)\b', command_lower):
        return 'straight'
    else:
        return 'other'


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

    import os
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


def predict(vlm, mlp, processor, sample, device):
    """Get model prediction for a sample."""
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
            {"type": "image", "image": sample["frontal_image"]},
            {"type": "image", "image": sample["topdown_image"]},
            {"type": "text", "text": user_text}
        ]}
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[sample["frontal_image"], sample["topdown_image"]], return_tensors="pt")

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    pixel_values = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
    image_grid_thw = inputs.get("image_grid_thw")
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
        hidden = outputs.hidden_states[-1]
        last_pos = attention_mask.sum(dim=1) - 1
        hidden_state = hidden[0, int(last_pos[0].item()), :].float()
        pred = mlp(hidden_state.unsqueeze(0))

    return pred[0].cpu().numpy()


def main():
    print("=" * 60)
    print("DEBUG 7: Trajectory Length Analysis")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    num_samples = 200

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
    print(f"Dataset: {len(dataset)} samples")

    np.random.seed(42)
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    # Collect data
    results = []

    for idx in tqdm(indices, desc="Evaluating"):
        sample = dataset[int(idx)]

        # GT trajectory
        gt_traj = sample["trajectory_array"].numpy()
        gt_length = compute_trajectory_length(gt_traj)
        gt_direction = classify_direction(gt_traj)
        gt_endpoint_x = gt_traj[-1, 0]
        gt_endpoint_y = gt_traj[-1, 1]

        # Prediction
        pred_traj = predict(vlm, mlp, processor, sample, device)
        pred_length = compute_trajectory_length(pred_traj)
        pred_direction = classify_direction(pred_traj)
        pred_endpoint_x = pred_traj[-1, 0]
        pred_endpoint_y = pred_traj[-1, 1]

        # Command info
        cmd_keyword = classify_command_keyword(sample['command'])

        results.append({
            'gt_length': gt_length,
            'pred_length': pred_length,
            'length_ratio': pred_length / (gt_length + 1e-6),
            'gt_direction': gt_direction,
            'pred_direction': pred_direction,
            'cmd_keyword': cmd_keyword,
            'gt_endpoint_x': gt_endpoint_x,
            'gt_endpoint_y': gt_endpoint_y,
            'pred_endpoint_x': pred_endpoint_x,
            'pred_endpoint_y': pred_endpoint_y,
            'command': sample['command']
        })

    # ========================================
    # PART 1: Overall Length Statistics
    # ========================================
    print("\n" + "=" * 60)
    print("PART 1: Overall Length Statistics")
    print("=" * 60)

    gt_lengths = np.array([r['gt_length'] for r in results])
    pred_lengths = np.array([r['pred_length'] for r in results])
    length_ratios = np.array([r['length_ratio'] for r in results])

    print(f"\nGround Truth Lengths:")
    print(f"  Mean: {np.mean(gt_lengths):.4f}")
    print(f"  Std:  {np.std(gt_lengths):.4f}")
    print(f"  Min:  {np.min(gt_lengths):.4f}")
    print(f"  Max:  {np.max(gt_lengths):.4f}")

    print(f"\nPredicted Lengths:")
    print(f"  Mean: {np.mean(pred_lengths):.4f}")
    print(f"  Std:  {np.std(pred_lengths):.4f}")
    print(f"  Min:  {np.min(pred_lengths):.4f}")
    print(f"  Max:  {np.max(pred_lengths):.4f}")

    print(f"\nLength Ratio (pred/gt):")
    print(f"  Mean: {np.mean(length_ratios):.4f}")
    print(f"  Std:  {np.std(length_ratios):.4f}")
    print(f"  Min:  {np.min(length_ratios):.4f}")
    print(f"  Max:  {np.max(length_ratios):.4f}")

    pct_shorter = np.mean(length_ratios < 0.9) * 100
    pct_similar = np.mean((length_ratios >= 0.9) & (length_ratios <= 1.1)) * 100
    pct_longer = np.mean(length_ratios > 1.1) * 100

    print(f"\nPrediction Length Comparison:")
    print(f"  Too short (<90% of GT): {pct_shorter:.1f}%")
    print(f"  Similar (90-110% of GT): {pct_similar:.1f}%")
    print(f"  Too long (>110% of GT): {pct_longer:.1f}%")

    # ========================================
    # PART 2: Length by GT Length Category
    # ========================================
    print("\n" + "=" * 60)
    print("PART 2: Analysis by GT Trajectory Length")
    print("=" * 60)

    # Categorize by GT length
    length_percentiles = np.percentile(gt_lengths, [33, 67])

    categories = []
    for gt_len in gt_lengths:
        if gt_len < length_percentiles[0]:
            categories.append('short')
        elif gt_len < length_percentiles[1]:
            categories.append('medium')
        else:
            categories.append('long')

    for cat in ['short', 'medium', 'long']:
        mask = np.array(categories) == cat
        if np.sum(mask) == 0:
            continue

        cat_gt_lengths = gt_lengths[mask]
        cat_pred_lengths = pred_lengths[mask]
        cat_ratios = length_ratios[mask]

        print(f"\n{cat.upper()} GT trajectories (n={np.sum(mask)}):")
        print(f"  GT length range: {np.min(cat_gt_lengths):.4f} - {np.max(cat_gt_lengths):.4f}")
        print(f"  Mean GT length: {np.mean(cat_gt_lengths):.4f}")
        print(f"  Mean pred length: {np.mean(cat_pred_lengths):.4f}")
        print(f"  Mean ratio: {np.mean(cat_ratios):.4f}")
        print(f"  % too short: {np.mean(cat_ratios < 0.9) * 100:.1f}%")

    # ========================================
    # PART 3: Length by Direction
    # ========================================
    print("\n" + "=" * 60)
    print("PART 3: Analysis by GT Direction")
    print("=" * 60)

    for direction in ['left', 'straight', 'right']:
        mask = np.array([r['gt_direction'] for r in results]) == direction
        if np.sum(mask) == 0:
            continue

        dir_gt_lengths = gt_lengths[mask]
        dir_pred_lengths = pred_lengths[mask]
        dir_ratios = length_ratios[mask]

        print(f"\n{direction.upper()} trajectories (n={np.sum(mask)}):")
        print(f"  Mean GT length: {np.mean(dir_gt_lengths):.4f}")
        print(f"  Mean pred length: {np.mean(dir_pred_lengths):.4f}")
        print(f"  Mean ratio: {np.mean(dir_ratios):.4f}")
        print(f"  % too short: {np.mean(dir_ratios < 0.9) * 100:.1f}%")

    # ========================================
    # PART 4: Length by Command Keyword
    # ========================================
    print("\n" + "=" * 60)
    print("PART 4: Analysis by Command Keyword")
    print("=" * 60)

    for keyword in ['left', 'right', 'straight', 'other']:
        mask = np.array([r['cmd_keyword'] for r in results]) == keyword
        if np.sum(mask) == 0:
            continue

        kw_gt_lengths = gt_lengths[mask]
        kw_pred_lengths = pred_lengths[mask]
        kw_ratios = length_ratios[mask]

        print(f"\n'{keyword}' commands (n={np.sum(mask)}):")
        print(f"  Mean GT length: {np.mean(kw_gt_lengths):.4f}")
        print(f"  Mean pred length: {np.mean(kw_pred_lengths):.4f}")
        print(f"  Mean ratio: {np.mean(kw_ratios):.4f}")

    # ========================================
    # PART 5: Endpoint Analysis
    # ========================================
    print("\n" + "=" * 60)
    print("PART 5: Endpoint Distance Analysis")
    print("=" * 60)

    gt_endpoint_dist = np.array([np.sqrt(r['gt_endpoint_x']**2 + r['gt_endpoint_y']**2) for r in results])
    pred_endpoint_dist = np.array([np.sqrt(r['pred_endpoint_x']**2 + r['pred_endpoint_y']**2) for r in results])

    print(f"\nEndpoint distance from origin:")
    print(f"  GT mean: {np.mean(gt_endpoint_dist):.4f}")
    print(f"  Pred mean: {np.mean(pred_endpoint_dist):.4f}")
    print(f"  Ratio: {np.mean(pred_endpoint_dist) / np.mean(gt_endpoint_dist):.4f}")

    # Correlation between GT length and prediction error
    correlation = np.corrcoef(gt_lengths, length_ratios)[0, 1]
    print(f"\nCorrelation between GT length and length ratio: {correlation:.4f}")

    if correlation < -0.3:
        print("  → Strong negative correlation: longer GT → shorter pred (relative)")
    elif correlation < -0.1:
        print("  → Weak negative correlation")
    else:
        print("  → No clear correlation")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    mean_ratio = np.mean(length_ratios)

    if mean_ratio < 0.7:
        print(f"\n⚠️  Predictions are MUCH SHORTER than GT (mean ratio: {mean_ratio:.2f})")
        print("   The model is severely underestimating trajectory length.")
    elif mean_ratio < 0.9:
        print(f"\n⚠️  Predictions are SHORTER than GT (mean ratio: {mean_ratio:.2f})")
        print("   The model tends to predict shorter trajectories.")
    elif mean_ratio > 1.1:
        print(f"\n⚠️  Predictions are LONGER than GT (mean ratio: {mean_ratio:.2f})")
    else:
        print(f"\n✓ Predictions have similar length to GT (mean ratio: {mean_ratio:.2f})")

    # Check if long trajectories are worse
    long_mask = np.array(categories) == 'long'
    short_mask = np.array(categories) == 'short'

    if np.sum(long_mask) > 0 and np.sum(short_mask) > 0:
        long_ratio = np.mean(length_ratios[long_mask])
        short_ratio = np.mean(length_ratios[short_mask])

        print(f"\nLength ratio for SHORT GT: {short_ratio:.4f}")
        print(f"Length ratio for LONG GT:  {long_ratio:.4f}")

        if long_ratio < short_ratio - 0.1:
            print("\n⚠️  Model struggles MORE with long trajectories!")
            print("   This suggests regression to mean - model predicts 'average' length.")

    # ========================================
    # Save Visualization
    # ========================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: GT vs Pred length scatter
    ax = axes[0, 0]
    ax.scatter(gt_lengths, pred_lengths, alpha=0.5, s=30)
    max_len = max(np.max(gt_lengths), np.max(pred_lengths))
    ax.plot([0, max_len], [0, max_len], 'r--', label='Perfect prediction')
    ax.set_xlabel('GT Trajectory Length')
    ax.set_ylabel('Predicted Trajectory Length')
    ax.set_title('GT vs Predicted Trajectory Length')
    ax.legend()

    # Plot 2: Length ratio histogram
    ax = axes[0, 1]
    ax.hist(length_ratios, bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(x=1.0, color='red', linestyle='--', label='Perfect (1.0)')
    ax.axvline(x=np.mean(length_ratios), color='orange', linestyle='-', label=f'Mean ({np.mean(length_ratios):.2f})')
    ax.set_xlabel('Length Ratio (pred/gt)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Length Ratios')
    ax.legend()

    # Plot 3: Length ratio by GT length category
    ax = axes[1, 0]
    cat_data = []
    cat_labels = []
    for cat in ['short', 'medium', 'long']:
        mask = np.array(categories) == cat
        if np.sum(mask) > 0:
            cat_data.append(length_ratios[mask])
            cat_labels.append(f'{cat}\n(n={np.sum(mask)})')

    bp = ax.boxplot(cat_data, labels=cat_labels, patch_artist=True)
    colors = ['lightblue', 'lightgreen', 'lightyellow']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax.axhline(y=1.0, color='red', linestyle='--', label='Perfect (1.0)')
    ax.set_ylabel('Length Ratio (pred/gt)')
    ax.set_title('Length Ratio by GT Trajectory Length Category')
    ax.legend()

    # Plot 4: Endpoint comparison
    ax = axes[1, 1]
    colors_map = {'left': 'blue', 'straight': 'green', 'right': 'red'}
    for direction in ['left', 'straight', 'right']:
        mask = np.array([r['gt_direction'] for r in results]) == direction
        if np.sum(mask) == 0:
            continue
        gt_x = np.array([r['gt_endpoint_x'] for r in results])[mask]
        gt_y = np.array([r['gt_endpoint_y'] for r in results])[mask]
        pred_x = np.array([r['pred_endpoint_x'] for r in results])[mask]
        pred_y = np.array([r['pred_endpoint_y'] for r in results])[mask]

        ax.scatter(gt_x, gt_y, c=colors_map[direction], marker='o', alpha=0.3, s=30, label=f'GT {direction}')
        ax.scatter(pred_x, pred_y, c=colors_map[direction], marker='x', alpha=0.3, s=30)

    ax.set_xlabel('Endpoint X')
    ax.set_ylabel('Endpoint Y')
    ax.set_title('GT (circles) vs Pred (x) Endpoints by Direction')
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/07_trajectory_length.png', dpi=150)
    print("\nSaved: debug/07_trajectory_length.png")


if __name__ == "__main__":
    main()
