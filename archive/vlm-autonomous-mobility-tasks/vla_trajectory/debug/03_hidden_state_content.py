"""
Debug 3: Hidden State Content Analysis

Purpose: What information does the hidden state vector carry?

Method:
- Extract hidden states for 100 samples
- Analyze the 2048-dim vector:
  - Basic stats: mean, std, min, max, sparsity
  - Which dimensions have highest variance?
- Train simple linear probe on hidden state to predict:
  - Direction (left/right/straight) → measures if direction info is encoded
  - Trajectory length → measures if length info is encoded
  - Endpoint (x, y) → measures if destination info is encoded
- If probe accuracy is low → hidden state doesn't contain this info
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory')

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from dataset_mlp import Talk2CarTrajectoryMLPDataset
from model_mlp import TrajectoryMLP


def classify_direction(trajectory, threshold=0.02):
    """Classify trajectory direction based on Y endpoint."""
    y_end = trajectory[-1, 1]
    if y_end < -threshold:
        return 0  # left
    elif y_end > threshold:
        return 2  # right
    else:
        return 1  # straight


def compute_trajectory_length(trajectory):
    """Compute total trajectory length (sum of segment distances)."""
    diffs = np.diff(trajectory, axis=0)
    segment_lengths = np.sqrt(np.sum(diffs ** 2, axis=1))
    return np.sum(segment_lengths)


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

    return vlm, next(vlm.parameters()).device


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

    return hidden_state.cpu().numpy()


def main():
    print("=" * 60)
    print("DEBUG 3: Hidden State Content Analysis")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    num_samples = 150  # Use 150 samples (100 train, 50 test for probes)

    # Load model
    vlm, device = load_model(checkpoint)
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

    # Collect hidden states and labels
    hidden_states = []
    directions = []
    lengths = []
    endpoints_x = []
    endpoints_y = []
    commands = []

    for idx in tqdm(indices, desc="Extracting hidden states"):
        sample = dataset[int(idx)]

        # Extract hidden state
        hs = extract_hidden_state(vlm, processor, sample, device)
        hidden_states.append(hs)

        # Extract labels from GT trajectory
        gt_traj = sample["trajectory_array"].numpy()
        directions.append(classify_direction(gt_traj))
        lengths.append(compute_trajectory_length(gt_traj))
        endpoints_x.append(gt_traj[-1, 0])
        endpoints_y.append(gt_traj[-1, 1])
        commands.append(sample["command"])

    hidden_states = np.array(hidden_states)
    directions = np.array(directions)
    lengths = np.array(lengths)
    endpoints_x = np.array(endpoints_x)
    endpoints_y = np.array(endpoints_y)

    # ========================================
    # PART 1: Basic Statistics
    # ========================================
    print("\n" + "=" * 60)
    print("PART 1: Hidden State Statistics")
    print("=" * 60)

    print(f"\nHidden state shape: {hidden_states.shape}")
    print(f"  Mean: {np.mean(hidden_states):.4f}")
    print(f"  Std:  {np.std(hidden_states):.4f}")
    print(f"  Min:  {np.min(hidden_states):.4f}")
    print(f"  Max:  {np.max(hidden_states):.4f}")

    # Sparsity (% of near-zero values)
    sparsity = np.mean(np.abs(hidden_states) < 0.01)
    print(f"  Sparsity (|x| < 0.01): {sparsity:.1%}")

    # Per-dimension variance
    dim_variance = np.var(hidden_states, axis=0)
    print(f"\nPer-dimension variance:")
    print(f"  Mean variance: {np.mean(dim_variance):.6f}")
    print(f"  Max variance:  {np.max(dim_variance):.6f}")
    print(f"  Min variance:  {np.min(dim_variance):.6f}")

    # Top 10 highest variance dimensions
    top_var_dims = np.argsort(dim_variance)[-10:][::-1]
    print(f"\nTop 10 highest variance dimensions:")
    for i, dim in enumerate(top_var_dims):
        print(f"  {i+1}. Dim {dim}: variance = {dim_variance[dim]:.6f}")

    # ========================================
    # PART 2: Linear Probes
    # ========================================
    print("\n" + "=" * 60)
    print("PART 2: Linear Probes (Does hidden state encode trajectory info?)")
    print("=" * 60)

    # Standardize features
    scaler = StandardScaler()
    hs_scaled = scaler.fit_transform(hidden_states)

    # Probe 1: Direction classification
    print("\n--- Probe 1: Direction Classification ---")
    direction_labels = ['left', 'straight', 'right']
    print(f"Class distribution: {dict(zip(direction_labels, np.bincount(directions, minlength=3)))}")

    clf_dir = LogisticRegression(max_iter=1000, random_state=42)
    scores_dir = cross_val_score(clf_dir, hs_scaled, directions, cv=5, scoring='accuracy')
    print(f"5-fold CV Accuracy: {np.mean(scores_dir):.1%} ± {np.std(scores_dir):.1%}")

    # Baseline: random chance
    baseline_dir = 1.0 / 3  # 3 classes
    print(f"Random baseline: {baseline_dir:.1%}")

    if np.mean(scores_dir) > baseline_dir + 0.1:
        print("→ Hidden state DOES encode direction information")
    else:
        print("→ Hidden state does NOT encode direction information well")

    # Probe 2: Trajectory length regression
    print("\n--- Probe 2: Trajectory Length Regression ---")
    print(f"Length range: {np.min(lengths):.2f} to {np.max(lengths):.2f}")

    reg_len = Ridge(alpha=1.0)
    scores_len = cross_val_score(reg_len, hs_scaled, lengths, cv=5, scoring='r2')
    print(f"5-fold CV R²: {np.mean(scores_len):.3f} ± {np.std(scores_len):.3f}")

    if np.mean(scores_len) > 0.3:
        print("→ Hidden state DOES encode trajectory length")
    elif np.mean(scores_len) > 0.1:
        print("→ Hidden state encodes trajectory length WEAKLY")
    else:
        print("→ Hidden state does NOT encode trajectory length")

    # Probe 3: Endpoint X regression
    print("\n--- Probe 3: Endpoint X Regression ---")
    print(f"Endpoint X range: {np.min(endpoints_x):.2f} to {np.max(endpoints_x):.2f}")

    reg_x = Ridge(alpha=1.0)
    scores_x = cross_val_score(reg_x, hs_scaled, endpoints_x, cv=5, scoring='r2')
    print(f"5-fold CV R²: {np.mean(scores_x):.3f} ± {np.std(scores_x):.3f}")

    if np.mean(scores_x) > 0.3:
        print("→ Hidden state DOES encode endpoint X (forward distance)")
    elif np.mean(scores_x) > 0.1:
        print("→ Hidden state encodes endpoint X WEAKLY")
    else:
        print("→ Hidden state does NOT encode endpoint X")

    # Probe 4: Endpoint Y regression
    print("\n--- Probe 4: Endpoint Y Regression ---")
    print(f"Endpoint Y range: {np.min(endpoints_y):.2f} to {np.max(endpoints_y):.2f}")

    reg_y = Ridge(alpha=1.0)
    scores_y = cross_val_score(reg_y, hs_scaled, endpoints_y, cv=5, scoring='r2')
    print(f"5-fold CV R²: {np.mean(scores_y):.3f} ± {np.std(scores_y):.3f}")

    if np.mean(scores_y) > 0.3:
        print("→ Hidden state DOES encode endpoint Y (lateral direction)")
    elif np.mean(scores_y) > 0.1:
        print("→ Hidden state encodes endpoint Y WEAKLY")
    else:
        print("→ Hidden state does NOT encode endpoint Y")

    # ========================================
    # PART 3: Correlation Analysis
    # ========================================
    print("\n" + "=" * 60)
    print("PART 3: Dimension-Label Correlations")
    print("=" * 60)

    # Find dimensions most correlated with direction
    # Convert direction to numeric for correlation
    dir_numeric = (directions - 1).astype(float)  # -1=left, 0=straight, 1=right

    correlations_dir = np.array([np.corrcoef(hidden_states[:, d], dir_numeric)[0, 1]
                                  for d in range(hidden_states.shape[1])])
    correlations_dir = np.nan_to_num(correlations_dir)

    top_corr_dims = np.argsort(np.abs(correlations_dir))[-10:][::-1]
    print("\nTop 10 dimensions correlated with direction:")
    for i, dim in enumerate(top_corr_dims):
        print(f"  {i+1}. Dim {dim}: r = {correlations_dir[dim]:.4f}")

    # Find dimensions most correlated with length
    correlations_len = np.array([np.corrcoef(hidden_states[:, d], lengths)[0, 1]
                                  for d in range(hidden_states.shape[1])])
    correlations_len = np.nan_to_num(correlations_len)

    top_corr_dims_len = np.argsort(np.abs(correlations_len))[-10:][::-1]
    print("\nTop 10 dimensions correlated with trajectory length:")
    for i, dim in enumerate(top_corr_dims_len):
        print(f"  {i+1}. Dim {dim}: r = {correlations_len[dim]:.4f}")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    dir_acc = np.mean(scores_dir)
    len_r2 = np.mean(scores_len)
    x_r2 = np.mean(scores_x)
    y_r2 = np.mean(scores_y)

    print(f"\nLinear Probe Summary:")
    print(f"  Direction accuracy: {dir_acc:.1%} (baseline: 33.3%)")
    print(f"  Length R²:          {len_r2:.3f}")
    print(f"  Endpoint X R²:      {x_r2:.3f}")
    print(f"  Endpoint Y R²:      {y_r2:.3f}")

    if dir_acc < 0.45:
        print("\n⚠️  Direction info is WEAK in hidden state.")
        print("   The VLM may not be encoding command direction properly.")
    else:
        print("\n✓ Direction info is present in hidden state.")

    if y_r2 < 0.2:
        print("\n⚠️  Lateral direction (Y) is WEAK in hidden state.")
        print("   This explains why left/right turns are not predicted well.")

    # Save visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Hidden state variance histogram
    ax = axes[0, 0]
    ax.hist(dim_variance, bins=50, edgecolor='black')
    ax.set_xlabel('Dimension Variance')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Per-Dimension Variance')

    # Plot 2: Probe results
    ax = axes[0, 1]
    probe_names = ['Direction\n(Acc)', 'Length\n(R²)', 'Endpoint X\n(R²)', 'Endpoint Y\n(R²)']
    probe_scores = [dir_acc, len_r2, x_r2, y_r2]
    colors = ['green' if s > 0.4 else 'orange' if s > 0.2 else 'red' for s in probe_scores]
    bars = ax.bar(probe_names, probe_scores, color=colors)
    ax.axhline(y=0.333, color='gray', linestyle='--', label='Random (direction)')
    ax.set_ylabel('Score')
    ax.set_title('Linear Probe Results')
    ax.set_ylim(0, 1)
    ax.legend()

    # Plot 3: Direction correlation heatmap (top 20 dims)
    ax = axes[1, 0]
    top20_dir = np.argsort(np.abs(correlations_dir))[-20:]
    ax.barh(range(20), correlations_dir[top20_dir])
    ax.set_yticks(range(20))
    ax.set_yticklabels([f'Dim {d}' for d in top20_dir])
    ax.set_xlabel('Correlation with Direction')
    ax.set_title('Top 20 Dims Correlated with Direction')
    ax.axvline(x=0, color='black', linestyle='-')

    # Plot 4: Sample hidden state visualization
    ax = axes[1, 1]
    im = ax.imshow(hidden_states[:20, :100], aspect='auto', cmap='coolwarm')
    ax.set_xlabel('Dimension (first 100)')
    ax.set_ylabel('Sample')
    ax.set_title('Hidden States (20 samples × 100 dims)')
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/03_hidden_state_content.png', dpi=150)
    print("\nSaved: debug/03_hidden_state_content.png")


if __name__ == "__main__":
    main()
