"""
Debug 9: Command Keyword Response

Purpose: Does model respond differently to direction keywords?

Method:
- Group samples by command keywords: "left", "right", "straight", "stop", "park"
- For each group:
  - Compute average predicted endpoint (x, y)
  - Compute average predicted trajectory length
  - Compute direction accuracy
- Check if:
  - "left" samples predict left (negative Y endpoint in ego-centric)
  - "right" samples predict right (positive Y endpoint in ego-centric)
  - If not → model ignores keywords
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
from collections import defaultdict

from dataset_mlp import Talk2CarTrajectoryMLPDataset
from model_mlp import TrajectoryMLP


def classify_direction(trajectory, threshold=0.02):
    """Classify trajectory direction based on Y endpoint."""
    y_end = trajectory[-1, 1]
    if y_end < -threshold:
        return 'left'
    elif y_end > threshold:
        return 'right'
    else:
        return 'straight'


def compute_trajectory_length(trajectory):
    """Compute total trajectory length."""
    diffs = np.diff(trajectory, axis=0)
    return np.sum(np.sqrt(np.sum(diffs ** 2, axis=1)))


def extract_keywords(command):
    """Extract all relevant keywords from command."""
    command_lower = command.lower()
    keywords = []

    # Direction keywords
    if re.search(r'\bleft\b', command_lower):
        keywords.append('left')
    if re.search(r'\bright\b', command_lower):
        keywords.append('right')
    if re.search(r'\b(straight|forward|ahead)\b', command_lower):
        keywords.append('straight')

    # Action keywords
    if re.search(r'\bstop\b', command_lower):
        keywords.append('stop')
    if re.search(r'\bpark\b', command_lower):
        keywords.append('park')
    if re.search(r'\bturn\b', command_lower):
        keywords.append('turn')
    if re.search(r'\bfollow\b', command_lower):
        keywords.append('follow')
    if re.search(r'\bovertake\b', command_lower):
        keywords.append('overtake')

    return keywords if keywords else ['none']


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
    print("DEBUG 9: Command Keyword Response")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    num_samples = 300  # Use more samples for better statistics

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

    # Collect results by keyword
    keyword_results = defaultdict(list)

    for idx in tqdm(indices, desc="Evaluating"):
        sample = dataset[int(idx)]
        keywords = extract_keywords(sample['command'])

        # Get prediction
        pred_traj = predict(vlm, mlp, processor, sample, device)

        # Get GT
        gt_traj = sample["trajectory_array"].numpy()

        result = {
            'pred_traj': pred_traj,
            'gt_traj': gt_traj,
            'pred_endpoint_x': pred_traj[-1, 0],
            'pred_endpoint_y': pred_traj[-1, 1],
            'gt_endpoint_x': gt_traj[-1, 0],
            'gt_endpoint_y': gt_traj[-1, 1],
            'pred_length': compute_trajectory_length(pred_traj),
            'gt_length': compute_trajectory_length(gt_traj),
            'pred_direction': classify_direction(pred_traj),
            'gt_direction': classify_direction(gt_traj),
            'command': sample['command']
        }

        for kw in keywords:
            keyword_results[kw].append(result)

    # ========================================
    # PART 1: Keyword Distribution
    # ========================================
    print("\n" + "=" * 60)
    print("PART 1: Keyword Distribution")
    print("=" * 60)

    print("\nSamples per keyword:")
    for kw, results in sorted(keyword_results.items(), key=lambda x: -len(x[1])):
        print(f"  {kw}: {len(results)}")

    # ========================================
    # PART 2: Direction Keywords Analysis
    # ========================================
    print("\n" + "=" * 60)
    print("PART 2: Direction Keyword Response")
    print("=" * 60)

    direction_keywords = ['left', 'right', 'straight']

    print("\nIn ego-centric coordinates:")
    print("  Negative Y = LEFT turn")
    print("  Positive Y = RIGHT turn")

    for kw in direction_keywords:
        if kw not in keyword_results or len(keyword_results[kw]) == 0:
            print(f"\n{kw.upper()}: No samples")
            continue

        results = keyword_results[kw]
        n = len(results)

        # Endpoint statistics
        pred_y = np.array([r['pred_endpoint_y'] for r in results])
        pred_x = np.array([r['pred_endpoint_x'] for r in results])
        gt_y = np.array([r['gt_endpoint_y'] for r in results])

        # Direction accuracy
        correct = sum(1 for r in results if r['pred_direction'] == kw)
        accuracy = correct / n

        # Check if prediction goes in expected direction
        if kw == 'left':
            expected_direction = pred_y < 0
        elif kw == 'right':
            expected_direction = pred_y > 0
        else:  # straight
            expected_direction = np.abs(pred_y) < 0.05

        pct_expected = np.mean(expected_direction) * 100

        print(f"\n'{kw.upper()}' commands (n={n}):")
        print(f"  Predicted endpoint Y: mean={np.mean(pred_y):.4f}, std={np.std(pred_y):.4f}")
        print(f"  GT endpoint Y:        mean={np.mean(gt_y):.4f}, std={np.std(gt_y):.4f}")
        print(f"  Direction accuracy: {correct}/{n} = {accuracy:.1%}")
        print(f"  % predictions in expected direction: {pct_expected:.1f}%")

        if kw == 'left' and np.mean(pred_y) > 0:
            print(f"  ⚠️  WRONG: 'left' commands produce positive Y (right direction)!")
        elif kw == 'right' and np.mean(pred_y) < 0:
            print(f"  ⚠️  WRONG: 'right' commands produce negative Y (left direction)!")
        elif kw == 'left' and np.mean(pred_y) > -0.02:
            print(f"  ⚠️  WEAK: 'left' commands produce nearly straight trajectories")
        elif kw == 'right' and np.mean(pred_y) < 0.02:
            print(f"  ⚠️  WEAK: 'right' commands produce nearly straight trajectories")

    # ========================================
    # PART 3: Cross-Keyword Comparison
    # ========================================
    print("\n" + "=" * 60)
    print("PART 3: Cross-Keyword Comparison")
    print("=" * 60)

    if 'left' in keyword_results and 'right' in keyword_results:
        left_y = np.mean([r['pred_endpoint_y'] for r in keyword_results['left']])
        right_y = np.mean([r['pred_endpoint_y'] for r in keyword_results['right']])

        print(f"\nMean predicted endpoint Y:")
        print(f"  'left' commands:  {left_y:.4f}")
        print(f"  'right' commands: {right_y:.4f}")
        print(f"  Difference: {right_y - left_y:.4f}")

        if right_y - left_y > 0.02:
            print(f"\n✓ Model shows SOME differentiation between left and right")
            print(f"   'right' commands produce more positive Y than 'left'")
        elif abs(right_y - left_y) < 0.01:
            print(f"\n⚠️  Model shows NO differentiation between left and right!")
            print(f"   The predictions are nearly identical regardless of direction keyword.")
        else:
            print(f"\n⚠️  Model shows INVERTED response!")
            print(f"   'left' commands produce MORE positive Y than 'right'")

    # ========================================
    # PART 4: Action Keywords Analysis
    # ========================================
    print("\n" + "=" * 60)
    print("PART 4: Action Keyword Response")
    print("=" * 60)

    action_keywords = ['stop', 'park', 'turn', 'follow']

    for kw in action_keywords:
        if kw not in keyword_results or len(keyword_results[kw]) == 0:
            continue

        results = keyword_results[kw]
        n = len(results)

        pred_lengths = np.array([r['pred_length'] for r in results])
        gt_lengths = np.array([r['gt_length'] for r in results])

        print(f"\n'{kw}' commands (n={n}):")
        print(f"  Pred trajectory length: mean={np.mean(pred_lengths):.4f}")
        print(f"  GT trajectory length:   mean={np.mean(gt_lengths):.4f}")
        print(f"  Length ratio: {np.mean(pred_lengths) / np.mean(gt_lengths):.4f}")

        if kw in ['stop', 'park'] and np.mean(pred_lengths) > 0.5:
            print(f"  ⚠️  'stop'/'park' should have SHORT trajectories but predictions are longer")

    # ========================================
    # PART 5: Example Commands
    # ========================================
    print("\n" + "=" * 60)
    print("PART 5: Example Commands by Keyword")
    print("=" * 60)

    for kw in ['left', 'right', 'straight']:
        if kw not in keyword_results:
            continue

        print(f"\n{kw.upper()} command examples:")
        for r in keyword_results[kw][:3]:
            print(f"  Command: \"{r['command'][:60]}...\"")
            print(f"    GT endpoint Y: {r['gt_endpoint_y']:.4f}, Pred: {r['pred_endpoint_y']:.4f}")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    # Check overall direction keyword response
    issues = []

    if 'left' in keyword_results and 'right' in keyword_results:
        left_y = np.mean([r['pred_endpoint_y'] for r in keyword_results['left']])
        right_y = np.mean([r['pred_endpoint_y'] for r in keyword_results['right']])

        if right_y - left_y < 0.01:
            issues.append("Model does NOT differentiate between 'left' and 'right' keywords")

        if left_y > 0:
            issues.append("'left' commands produce wrong direction (positive Y)")

        if right_y < 0:
            issues.append("'right' commands produce wrong direction (negative Y)")

    # Check direction accuracies
    for kw in ['left', 'right', 'straight']:
        if kw in keyword_results:
            acc = sum(1 for r in keyword_results[kw] if r['pred_direction'] == kw) / len(keyword_results[kw])
            if acc < 0.4:
                issues.append(f"'{kw}' direction accuracy is very low ({acc:.1%})")

    if issues:
        print("\n⚠️  ISSUES FOUND:")
        for issue in issues:
            print(f"   - {issue}")
        print("\nThe model is NOT responding appropriately to direction keywords.")
        print("This confirms that the model ignores or misunderstands command semantics.")
    else:
        print("\n✓ Model shows appropriate response to direction keywords.")

    # ========================================
    # Save Visualization
    # ========================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: Endpoint Y distribution by direction keyword
    ax = axes[0, 0]
    colors = {'left': 'blue', 'right': 'red', 'straight': 'green'}

    data_to_plot = []
    labels = []
    for kw in ['left', 'straight', 'right']:
        if kw in keyword_results and len(keyword_results[kw]) > 0:
            pred_y = [r['pred_endpoint_y'] for r in keyword_results[kw]]
            data_to_plot.append(pred_y)
            labels.append(f'{kw}\n(n={len(pred_y)})')

    if data_to_plot:
        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
        for patch, kw in zip(bp['boxes'], ['left', 'straight', 'right'][:len(data_to_plot)]):
            patch.set_facecolor(colors.get(kw, 'gray'))
            patch.set_alpha(0.6)

    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax.set_ylabel('Predicted Endpoint Y')
    ax.set_title('Predicted Endpoint Y by Direction Keyword\n(Negative Y = Left, Positive Y = Right)')

    # Add expected direction annotations
    ax.axhspan(-1, 0, alpha=0.1, color='blue', label='Expected for LEFT')
    ax.axhspan(0, 1, alpha=0.1, color='red', label='Expected for RIGHT')

    # Plot 2: Direction accuracy per keyword
    ax = axes[0, 1]
    accuracies = []
    kw_labels = []
    for kw in ['left', 'straight', 'right']:
        if kw in keyword_results and len(keyword_results[kw]) > 0:
            acc = sum(1 for r in keyword_results[kw] if r['pred_direction'] == kw) / len(keyword_results[kw])
            accuracies.append(acc)
            kw_labels.append(kw)

    if accuracies:
        bars = ax.bar(kw_labels, accuracies, color=[colors.get(k, 'gray') for k in kw_labels])
        ax.axhline(y=1/3, color='gray', linestyle='--', label='Random baseline (33%)')
        ax.set_ylabel('Direction Accuracy')
        ax.set_title('Direction Prediction Accuracy by Keyword')
        ax.set_ylim(0, 1)
        ax.legend()

        # Annotate
        for i, acc in enumerate(accuracies):
            ax.annotate(f'{acc:.1%}', xy=(i, acc + 0.02), ha='center')

    # Plot 3: Average trajectory per keyword
    ax = axes[1, 0]
    for kw in ['left', 'straight', 'right']:
        if kw not in keyword_results or len(keyword_results[kw]) == 0:
            continue

        # Average prediction
        pred_trajs = np.array([r['pred_traj'] for r in keyword_results[kw]])
        avg_traj = np.mean(pred_trajs, axis=0)

        ax.plot(avg_traj[:, 0], avg_traj[:, 1], color=colors[kw],
                linewidth=2, label=f"'{kw}' commands")
        ax.scatter(avg_traj[-1, 0], avg_traj[-1, 1], color=colors[kw], s=100, marker='x')

    ax.set_xlabel('X (forward)')
    ax.set_ylabel('Y (lateral)')
    ax.set_title('Average Predicted Trajectory by Direction Keyword')
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_aspect('equal')

    # Plot 4: Scatter of endpoints
    ax = axes[1, 1]
    for kw in ['left', 'right', 'straight']:
        if kw not in keyword_results or len(keyword_results[kw]) == 0:
            continue

        pred_x = [r['pred_endpoint_x'] for r in keyword_results[kw]]
        pred_y = [r['pred_endpoint_y'] for r in keyword_results[kw]]

        ax.scatter(pred_x, pred_y, c=colors[kw], alpha=0.4, s=30, label=f"'{kw}' commands")

    ax.set_xlabel('Endpoint X')
    ax.set_ylabel('Endpoint Y')
    ax.set_title('Predicted Endpoints by Direction Keyword')
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/09_command_keywords.png', dpi=150)
    print("\nSaved: debug/09_command_keywords.png")


if __name__ == "__main__":
    main()
