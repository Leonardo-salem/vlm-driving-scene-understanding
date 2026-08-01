"""
Test: Do base VLM hidden states contain meaningful trajectory-relevant information?

We check:
1. Do hidden states vary between different samples (images + commands)?
2. Do similar commands produce similar hidden states?
3. Is there any correlation between hidden state and trajectory direction?

This helps us decide:
- If hidden states are meaningless → need to fine-tune VLM
- If hidden states already vary meaningfully → MLP might work on frozen VLM
"""

import torch
import numpy as np
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

from dataset import Talk2CarTrajectoryTextDataset


def main():
    print("=" * 60)
    print("Testing Base VLM Hidden States (No Training)")
    print("=" * 60)

    # Load base model (no LoRA, no training)
    print("\nLoading base Qwen2.5-VL-3B (4-bit quantized)...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()

    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        trust_remote_code=True
    )

    # Load dataset
    print("\nLoading dataset...")
    dataset = Talk2CarTrajectoryTextDataset(
        data_root="/extra-volume-300gb/datasets/talk2car_trajectory/data",
        split="val",
        num_waypoints=20,
        processor=processor,
        use_ego_centric=True,
    )

    # Sample diverse trajectories - stratified by direction
    print("\nSampling trajectories stratified by direction...")

    # First pass: classify all trajectories
    left_idx, straight_idx, right_idx = [], [], []
    for i in range(min(500, len(dataset))):  # Check first 500
        sample = dataset[i]
        traj = sample["trajectory_array"].numpy()
        end_x = traj[-1, 0]
        if end_x < -0.05:
            left_idx.append(i)
        elif end_x > 0.05:
            right_idx.append(i)
        else:
            straight_idx.append(i)

    print(f"  Found: {len(left_idx)} left, {len(straight_idx)} straight, {len(right_idx)} right")

    # Sample 10 from each (or all if fewer)
    np.random.seed(42)
    indices = []
    for group in [left_idx, straight_idx, right_idx]:
        if len(group) > 0:
            n = min(10, len(group))
            indices.extend(np.random.choice(group, n, replace=False).tolist())

    hidden_states = []
    trajectory_ends = []
    commands = []
    directions = []  # left, straight, right

    device = next(model.parameters()).device

    with torch.no_grad():
        for idx in indices:
            sample = dataset[int(idx)]

            # Get trajectory end point for direction classification
            traj = sample["trajectory_array"].numpy()
            end_x = traj[-1, 0]

            if end_x < -0.05:
                direction = "left"
            elif end_x > 0.05:
                direction = "right"
            else:
                direction = "straight"

            # Prepare inputs
            input_ids = sample["input_ids"].unsqueeze(0).to(device)
            attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
            pixel_values = sample["pixel_values"].to(device)
            image_grid_thw = sample.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)

            # Forward pass to get hidden states
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                output_hidden_states=True,
                return_dict=True,
            )

            # Get last token's hidden state from last layer
            last_hidden = outputs.hidden_states[-1]  # (1, seq_len, 2048)
            seq_len = attention_mask.sum().item()
            hidden_vec = last_hidden[0, int(seq_len) - 1, :].cpu().float().numpy()

            hidden_states.append(hidden_vec)
            trajectory_ends.append(traj[-1])
            commands.append(sample["command"][:50])
            directions.append(direction)

            print(f"  Sample {idx}: direction={direction}, end=({end_x:.2f}, {traj[-1,1]:.2f})")

    hidden_states = np.array(hidden_states)  # (30, 2048)
    trajectory_ends = np.array(trajectory_ends)  # (30, 2)

    print(f"\nHidden states shape: {hidden_states.shape}")

    # ============================================================
    # Test 1: Do hidden states vary?
    # ============================================================
    print("\n" + "=" * 60)
    print("TEST 1: Hidden State Variance")
    print("=" * 60)

    # Compute pairwise cosine similarities
    n_samples = len(hidden_states)
    similarities = cosine_similarity(hidden_states)

    # Get off-diagonal elements (exclude self-similarity)
    off_diag = similarities[np.triu_indices(n_samples, k=1)]

    print(f"  Mean cosine similarity: {off_diag.mean():.4f}")
    print(f"  Std cosine similarity: {off_diag.std():.4f}")
    print(f"  Min cosine similarity: {off_diag.min():.4f}")
    print(f"  Max cosine similarity: {off_diag.max():.4f}")

    if off_diag.std() < 0.01:
        print("  ⚠ WARNING: Hidden states are almost identical!")
    else:
        print("  ✓ Hidden states show variance across samples")

    # ============================================================
    # Test 2: Does direction correlate with hidden state?
    # ============================================================
    print("\n" + "=" * 60)
    print("TEST 2: Hidden State vs Direction Correlation")
    print("=" * 60)

    # PCA to visualize
    pca = PCA(n_components=2)
    hidden_2d = pca.fit_transform(hidden_states)

    print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")

    # Group by direction
    dir_to_idx = {"left": [], "straight": [], "right": []}
    for i, d in enumerate(directions):
        dir_to_idx[d].append(i)

    print(f"  Direction counts: left={len(dir_to_idx['left'])}, straight={len(dir_to_idx['straight'])}, right={len(dir_to_idx['right'])}")

    # Compute mean hidden state per direction
    for direction in ["left", "straight", "right"]:
        idx = dir_to_idx[direction]
        if len(idx) > 0:
            mean_2d = hidden_2d[idx].mean(axis=0)
            print(f"  {direction}: mean PCA = ({mean_2d[0]:.2f}, {mean_2d[1]:.2f})")

    # Check if directions cluster
    # Simple test: are left/right trajectories separable in PCA space?
    left_idx = dir_to_idx["left"]
    right_idx = dir_to_idx["right"]

    if len(left_idx) > 0 and len(right_idx) > 0:
        left_mean = hidden_2d[left_idx].mean(axis=0)
        right_mean = hidden_2d[right_idx].mean(axis=0)
        separation = np.linalg.norm(left_mean - right_mean)

        # Compare to overall std
        overall_std = hidden_2d.std()

        print(f"\n  Left-Right separation: {separation:.2f}")
        print(f"  Overall std: {overall_std:.2f}")
        print(f"  Separation / Std ratio: {separation / overall_std:.2f}")

        if separation > overall_std:
            print("  ✓ Left/Right trajectories show some separation in hidden space!")
        else:
            print("  ⚠ Left/Right trajectories NOT clearly separated in hidden space")

    # ============================================================
    # Test 3: Correlation between hidden state and trajectory end
    # ============================================================
    print("\n" + "=" * 60)
    print("TEST 3: Hidden State vs Trajectory End Correlation")
    print("=" * 60)

    # Compute correlation between PCA components and trajectory ends
    corr_x_pc1 = np.corrcoef(hidden_2d[:, 0], trajectory_ends[:, 0])[0, 1]
    corr_x_pc2 = np.corrcoef(hidden_2d[:, 1], trajectory_ends[:, 0])[0, 1]
    corr_y_pc1 = np.corrcoef(hidden_2d[:, 0], trajectory_ends[:, 1])[0, 1]
    corr_y_pc2 = np.corrcoef(hidden_2d[:, 1], trajectory_ends[:, 1])[0, 1]

    print(f"  Correlation (PC1 vs X_end): {corr_x_pc1:.3f}")
    print(f"  Correlation (PC2 vs X_end): {corr_x_pc2:.3f}")
    print(f"  Correlation (PC1 vs Y_end): {corr_y_pc1:.3f}")
    print(f"  Correlation (PC2 vs Y_end): {corr_y_pc2:.3f}")

    max_corr = max(abs(corr_x_pc1), abs(corr_x_pc2), abs(corr_y_pc1), abs(corr_y_pc2))

    if max_corr > 0.3:
        print(f"  ✓ Some correlation found! (max |r| = {max_corr:.3f})")
    else:
        print(f"  ⚠ Weak correlation (max |r| = {max_corr:.3f}) - VLM may need fine-tuning")

    # ============================================================
    # Visualize
    # ============================================================
    print("\n" + "=" * 60)
    print("Saving visualization...")
    print("=" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: PCA of hidden states colored by direction
    ax1 = axes[0]
    colors = {"left": "red", "straight": "gray", "right": "blue"}
    for direction in ["left", "straight", "right"]:
        idx = dir_to_idx[direction]
        if len(idx) > 0:
            ax1.scatter(hidden_2d[idx, 0], hidden_2d[idx, 1],
                       c=colors[direction], label=direction, alpha=0.7, s=100)
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.set_title("Hidden States (PCA) by Trajectory Direction")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Hidden PC1 vs Trajectory X end
    ax2 = axes[1]
    scatter = ax2.scatter(trajectory_ends[:, 0], hidden_2d[:, 0],
                         c=trajectory_ends[:, 1], cmap='coolwarm', alpha=0.7, s=100)
    ax2.set_xlabel("Trajectory X End (normalized)")
    ax2.set_ylabel("Hidden State PC1")
    ax2.set_title(f"PC1 vs Trajectory X End (r={corr_x_pc1:.3f})")
    plt.colorbar(scatter, ax=ax2, label="Y End")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("base_vlm_hidden_states_analysis.png", dpi=150)
    print("  Saved: base_vlm_hidden_states_analysis.png")

    # ============================================================
    # Conclusion
    # ============================================================
    print("\n" + "=" * 60)
    print("CONCLUSION")
    print("=" * 60)

    if off_diag.std() > 0.01 and max_corr > 0.2:
        print("""
  The base VLM hidden states VARY across samples and show SOME
  correlation with trajectory direction.

  RECOMMENDATION: Try training MLP head on frozen VLM first.
  If results are poor, then add LoRA fine-tuning.
        """)
    elif off_diag.std() > 0.01:
        print("""
  The base VLM hidden states VARY, but show WEAK correlation
  with trajectory direction.

  RECOMMENDATION: Fine-tune VLM with LoRA while training MLP.
  The VLM needs to learn trajectory-relevant representations.
        """)
    else:
        print("""
  The base VLM hidden states are NEARLY IDENTICAL across samples!

  RECOMMENDATION: Something is wrong. Check input processing.
  The VLM should produce different hidden states for different inputs.
        """)


if __name__ == "__main__":
    main()
