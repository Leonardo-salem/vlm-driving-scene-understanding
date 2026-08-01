"""
Debug 6: MLP Feature Mapping

Purpose: Has MLP learned to map command features to trajectory directions?

Method:
- Get hidden states and predictions for 200 samples
- Analyze MLP behavior:
  - For "left" commands: what trajectory does MLP output?
  - For "right" commands: what trajectory does MLP output?
  - Are they different? Or all similar?
- Check MLP intermediate activations:
  - After layer 1 (1024-dim)
  - After layer 2 (512-dim)
  - After layer 3 (256-dim)
- Do activations differ for left vs right commands?
- If activations are similar → MLP hasn't learned direction mapping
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


class MLPWithIntermediates(torch.nn.Module):
    """Wrapper to extract intermediate MLP activations."""

    def __init__(self, mlp):
        super().__init__()
        self.trajectory_mlp = mlp

    def forward(self, x):
        intermediates = {}

        # The MLP structure is:
        # mlp.mlp[0] = Linear(2048, 1024)
        # mlp.mlp[1] = ReLU
        # mlp.mlp[2] = Dropout
        # mlp.mlp[3] = Linear(1024, 512)
        # mlp.mlp[4] = ReLU
        # mlp.mlp[5] = Dropout
        # mlp.mlp[6] = Linear(512, 256)
        # mlp.mlp[7] = ReLU
        # mlp.mlp[8] = Dropout
        # mlp.mlp[9] = Linear(256, 40)

        # Layer 1: 2048 -> 1024
        x = self.trajectory_mlp.mlp[0](x)  # Linear
        x = self.trajectory_mlp.mlp[1](x)  # ReLU
        x = self.trajectory_mlp.mlp[2](x)  # Dropout
        intermediates['layer1'] = x.clone()

        # Layer 2: 1024 -> 512
        x = self.trajectory_mlp.mlp[3](x)  # Linear
        x = self.trajectory_mlp.mlp[4](x)  # ReLU
        x = self.trajectory_mlp.mlp[5](x)  # Dropout
        intermediates['layer2'] = x.clone()

        # Layer 3: 512 -> 256
        x = self.trajectory_mlp.mlp[6](x)  # Linear
        x = self.trajectory_mlp.mlp[7](x)  # ReLU
        x = self.trajectory_mlp.mlp[8](x)  # Dropout
        intermediates['layer3'] = x.clone()

        # Output layer: 256 -> 40
        x = self.trajectory_mlp.mlp[9](x)  # Linear
        intermediates['output'] = x.clone()

        return x, intermediates


def extract_hidden_state(vlm, processor, sample, device):
    """Extract hidden state for a sample."""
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

    return hidden_state


def main():
    print("=" * 60)
    print("DEBUG 6: MLP Feature Mapping")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    num_samples = 150

    # Load model
    vlm, mlp, device = load_model(checkpoint)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True)

    # Create MLP wrapper for intermediate activations
    mlp_wrapper = MLPWithIntermediates(mlp)
    mlp_wrapper.eval()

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
    results = {
        'left': {'hidden_states': [], 'predictions': [], 'intermediates': [], 'gt_directions': []},
        'right': {'hidden_states': [], 'predictions': [], 'intermediates': [], 'gt_directions': []},
        'straight': {'hidden_states': [], 'predictions': [], 'intermediates': [], 'gt_directions': []},
    }

    for idx in tqdm(indices, desc="Processing samples"):
        sample = dataset[int(idx)]

        # Get command keyword
        cmd_keyword = classify_command_keyword(sample['command'])
        if cmd_keyword not in ['left', 'right', 'straight']:
            continue

        # Extract hidden state
        hidden_state = extract_hidden_state(vlm, processor, sample, device)

        # Get MLP prediction and intermediates
        with torch.no_grad():
            pred, intermediates = mlp_wrapper(hidden_state.unsqueeze(0))

        pred_np = pred[0].cpu().numpy()
        gt_traj = sample["trajectory_array"].numpy()
        gt_dir = classify_direction(gt_traj)

        results[cmd_keyword]['hidden_states'].append(hidden_state.cpu().numpy())
        results[cmd_keyword]['predictions'].append(pred_np)
        results[cmd_keyword]['intermediates'].append({k: v[0].cpu().numpy() for k, v in intermediates.items()})
        results[cmd_keyword]['gt_directions'].append(gt_dir)

    # ========================================
    # PART 1: Prediction Analysis by Command Keyword
    # ========================================
    print("\n" + "=" * 60)
    print("PART 1: Predictions by Command Keyword")
    print("=" * 60)

    for keyword in ['left', 'right', 'straight']:
        if len(results[keyword]['predictions']) == 0:
            print(f"\n{keyword.upper()}: No samples")
            continue

        preds = np.array(results[keyword]['predictions'])
        n_samples = len(preds)

        # Reshape to (n_samples, 20, 2)
        preds_reshaped = preds.reshape(n_samples, 20, 2)

        # Average endpoint
        avg_endpoint = np.mean(preds_reshaped[:, -1, :], axis=0)
        std_endpoint = np.std(preds_reshaped[:, -1, :], axis=0)

        # Predicted directions
        pred_directions = [classify_direction(p) for p in preds_reshaped]
        dir_counts = {d: pred_directions.count(d) for d in ['left', 'straight', 'right']}

        print(f"\n{keyword.upper()} commands ({n_samples} samples):")
        print(f"  Average endpoint: ({avg_endpoint[0]:.3f}, {avg_endpoint[1]:.3f})")
        print(f"  Std endpoint:     ({std_endpoint[0]:.3f}, {std_endpoint[1]:.3f})")
        print(f"  Predicted directions: {dir_counts}")

        # Check if predictions match command
        correct = dir_counts.get(keyword, 0)
        accuracy = correct / n_samples if n_samples > 0 else 0
        print(f"  Command-aligned predictions: {correct}/{n_samples} = {accuracy:.1%}")

    # ========================================
    # PART 2: Compare Predictions Between Groups
    # ========================================
    print("\n" + "=" * 60)
    print("PART 2: Are predictions DIFFERENT between command groups?")
    print("=" * 60)

    if len(results['left']['predictions']) > 0 and len(results['right']['predictions']) > 0:
        left_preds = np.array(results['left']['predictions'])
        right_preds = np.array(results['right']['predictions'])

        # Average prediction for each group
        left_avg = np.mean(left_preds, axis=0).reshape(20, 2)
        right_avg = np.mean(right_preds, axis=0).reshape(20, 2)

        # Compute difference
        diff = np.mean(np.abs(left_avg - right_avg))
        endpoint_diff = np.linalg.norm(left_avg[-1] - right_avg[-1])

        print(f"\nLEFT vs RIGHT predictions:")
        print(f"  Mean absolute difference: {diff:.4f}")
        print(f"  Endpoint distance: {endpoint_diff:.4f}")
        print(f"  Left avg endpoint:  ({left_avg[-1, 0]:.3f}, {left_avg[-1, 1]:.3f})")
        print(f"  Right avg endpoint: ({right_avg[-1, 0]:.3f}, {right_avg[-1, 1]:.3f})")

        if endpoint_diff < 0.05:
            print("\n  ⚠️  Predictions are VERY SIMILAR for left vs right!")
            print("     MLP may not be distinguishing direction commands.")
        elif endpoint_diff < 0.1:
            print("\n  ⚠️  Predictions are SOMEWHAT similar for left vs right.")
        else:
            print("\n  ✓ Predictions are DIFFERENT for left vs right.")

    # ========================================
    # PART 3: MLP Intermediate Activations
    # ========================================
    print("\n" + "=" * 60)
    print("PART 3: MLP Intermediate Activations")
    print("=" * 60)

    layer_names = ['layer1', 'layer2', 'layer3']

    for layer in layer_names:
        print(f"\n{layer} activations:")

        for keyword in ['left', 'right', 'straight']:
            if len(results[keyword]['intermediates']) == 0:
                continue

            activations = np.array([inter[layer] for inter in results[keyword]['intermediates']])
            mean_act = np.mean(activations)
            std_act = np.std(activations)
            sparsity = np.mean(np.abs(activations) < 0.01)

            print(f"  {keyword}: mean={mean_act:.4f}, std={std_act:.4f}, sparsity={sparsity:.1%}")

        # Compare left vs right
        if len(results['left']['intermediates']) > 0 and len(results['right']['intermediates']) > 0:
            left_act = np.array([inter[layer] for inter in results['left']['intermediates']])
            right_act = np.array([inter[layer] for inter in results['right']['intermediates']])

            # Average activation per group
            left_avg = np.mean(left_act, axis=0)
            right_avg = np.mean(right_act, axis=0)

            # Cosine similarity
            cos_sim = np.dot(left_avg, right_avg) / (np.linalg.norm(left_avg) * np.linalg.norm(right_avg) + 1e-8)
            l2_dist = np.linalg.norm(left_avg - right_avg)

            print(f"  Left vs Right: cos_sim={cos_sim:.4f}, L2_dist={l2_dist:.4f}")

    # ========================================
    # PART 4: Activation Variance Analysis
    # ========================================
    print("\n" + "=" * 60)
    print("PART 4: Does MLP differentiate based on command?")
    print("=" * 60)

    # Compute within-group and between-group variance for each layer
    for layer in layer_names:
        all_activations = []
        all_labels = []

        for keyword in ['left', 'right', 'straight']:
            for inter in results[keyword]['intermediates']:
                all_activations.append(inter[layer])
                all_labels.append(keyword)

        if len(all_activations) < 10:
            continue

        all_activations = np.array(all_activations)
        all_labels = np.array(all_labels)

        # Within-group variance (average variance within each group)
        within_var = 0
        for keyword in ['left', 'right', 'straight']:
            mask = all_labels == keyword
            if np.sum(mask) > 1:
                within_var += np.mean(np.var(all_activations[mask], axis=0))
        within_var /= 3

        # Between-group variance (variance of group means)
        group_means = []
        for keyword in ['left', 'right', 'straight']:
            mask = all_labels == keyword
            if np.sum(mask) > 0:
                group_means.append(np.mean(all_activations[mask], axis=0))

        if len(group_means) > 1:
            between_var = np.mean(np.var(group_means, axis=0))
        else:
            between_var = 0

        ratio = between_var / (within_var + 1e-8)

        print(f"\n{layer}:")
        print(f"  Within-group variance:  {within_var:.6f}")
        print(f"  Between-group variance: {between_var:.6f}")
        print(f"  Ratio (between/within): {ratio:.4f}")

        if ratio < 0.01:
            print(f"  ⚠️  Very low ratio - MLP doesn't differentiate commands at this layer")
        elif ratio < 0.1:
            print(f"  ⚠️  Low ratio - weak differentiation")
        else:
            print(f"  ✓ Some differentiation present")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    # Check if predictions differ for left vs right
    if len(results['left']['predictions']) > 0 and len(results['right']['predictions']) > 0:
        left_endpoints = np.array([p.reshape(20, 2)[-1, 1] for p in results['left']['predictions']])
        right_endpoints = np.array([p.reshape(20, 2)[-1, 1] for p in results['right']['predictions']])

        left_mean_y = np.mean(left_endpoints)
        right_mean_y = np.mean(right_endpoints)

        # In ego-centric: negative Y = left, positive Y = right
        expected_left_y = -0.1  # Should be negative
        expected_right_y = 0.1  # Should be positive

        print(f"\nEndpoint Y analysis (ego-centric: negative=left, positive=right):")
        print(f"  'left' commands → avg endpoint Y: {left_mean_y:.4f} (should be negative)")
        print(f"  'right' commands → avg endpoint Y: {right_mean_y:.4f} (should be positive)")

        if left_mean_y > right_mean_y:
            print("\n  ⚠️  INVERTED! 'left' commands produce MORE positive Y than 'right' commands.")
            print("     MLP has NOT learned correct direction mapping.")
        elif abs(left_mean_y - right_mean_y) < 0.02:
            print("\n  ⚠️  Nearly identical Y endpoints for left vs right commands.")
            print("     MLP is NOT differentiating directions.")
        else:
            if left_mean_y < 0 and right_mean_y > 0:
                print("\n  ✓ MLP has learned correct direction mapping (left→negative Y, right→positive Y)")
            else:
                print("\n  ⚠️  Direction mapping is partially correct but may be weak.")

    # ========================================
    # Save Visualization
    # ========================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: Average predicted trajectories by command keyword
    ax = axes[0, 0]
    colors = {'left': 'blue', 'right': 'red', 'straight': 'green'}

    for keyword in ['left', 'right', 'straight']:
        if len(results[keyword]['predictions']) == 0:
            continue
        preds = np.array(results[keyword]['predictions']).reshape(-1, 20, 2)
        avg_traj = np.mean(preds, axis=0)
        std_traj = np.std(preds, axis=0)

        ax.plot(avg_traj[:, 0], avg_traj[:, 1], color=colors[keyword],
                linewidth=2, label=f'{keyword} commands')
        ax.fill_between(avg_traj[:, 0],
                        avg_traj[:, 1] - std_traj[:, 1],
                        avg_traj[:, 1] + std_traj[:, 1],
                        alpha=0.2, color=colors[keyword])
        ax.scatter(avg_traj[-1, 0], avg_traj[-1, 1], color=colors[keyword], s=100, marker='x')

    ax.set_xlabel('X (forward)')
    ax.set_ylabel('Y (lateral)')
    ax.set_title('Average Predicted Trajectories by Command Keyword')
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_aspect('equal')

    # Plot 2: Endpoint distribution
    ax = axes[0, 1]
    for keyword in ['left', 'right', 'straight']:
        if len(results[keyword]['predictions']) == 0:
            continue
        preds = np.array(results[keyword]['predictions']).reshape(-1, 20, 2)
        endpoints = preds[:, -1, :]
        ax.scatter(endpoints[:, 0], endpoints[:, 1], c=colors[keyword],
                   label=keyword, alpha=0.5, s=30)

    ax.set_xlabel('Endpoint X')
    ax.set_ylabel('Endpoint Y')
    ax.set_title('Predicted Endpoint Distribution by Command')
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    # Plot 3: MLP activation statistics across layers
    ax = axes[1, 0]
    layer_dims = {'layer1': 1024, 'layer2': 512, 'layer3': 256}
    x_pos = np.arange(len(layer_names))
    width = 0.25

    for i, keyword in enumerate(['left', 'right', 'straight']):
        if len(results[keyword]['intermediates']) == 0:
            continue
        means = [np.mean(np.abs([inter[layer] for inter in results[keyword]['intermediates']]))
                 for layer in layer_names]
        ax.bar(x_pos + i * width, means, width, label=keyword, color=colors[keyword], alpha=0.7)

    ax.set_xticks(x_pos + width)
    ax.set_xticklabels([f'{l}\n({layer_dims[l]} dim)' for l in layer_names])
    ax.set_ylabel('Mean |Activation|')
    ax.set_title('MLP Layer Activations by Command Keyword')
    ax.legend()

    # Plot 4: Prediction direction accuracy
    ax = axes[1, 1]
    keywords = ['left', 'right', 'straight']
    accuracies = []

    for keyword in keywords:
        if len(results[keyword]['predictions']) == 0:
            accuracies.append(0)
            continue
        preds = np.array(results[keyword]['predictions']).reshape(-1, 20, 2)
        pred_dirs = [classify_direction(p) for p in preds]
        acc = sum(1 for d in pred_dirs if d == keyword) / len(pred_dirs)
        accuracies.append(acc)

    bars = ax.bar(keywords, accuracies, color=[colors[k] for k in keywords])
    ax.axhline(y=1/3, color='gray', linestyle='--', label='Random baseline')
    ax.set_ylabel('Direction Accuracy')
    ax.set_title('Does MLP predict correct direction for command?')
    ax.set_ylim(0, 1)
    ax.legend()

    # Annotate bars
    for i, acc in enumerate(accuracies):
        ax.annotate(f'{acc:.1%}', xy=(i, acc + 0.02), ha='center')

    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/06_mlp_feature_mapping.png', dpi=150)
    print("\nSaved: debug/06_mlp_feature_mapping.png")


if __name__ == "__main__":
    main()
