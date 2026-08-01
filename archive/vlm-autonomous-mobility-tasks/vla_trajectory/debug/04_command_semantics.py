"""
Debug 4: Command Semantics in Hidden State

Purpose: Does hidden state encode command semantics properly?

Method:
- Extract hidden states for samples with specific keywords:
  - "left" commands (50 samples)
  - "right" commands (50 samples)
  - "straight/forward" commands (50 samples)
- Compute:
  - Mean hidden state per keyword group
  - Cosine similarity WITHIN group (should be high)
  - Cosine similarity BETWEEN groups (should be lower)
- Visualize with PCA/t-SNE colored by command keyword
- If all groups overlap → command semantics NOT encoded
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory')

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import re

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


def classify_command_keyword(command):
    """Classify command by keyword."""
    command_lower = command.lower()

    # Check for direction keywords
    if re.search(r'\bleft\b', command_lower):
        return 'left'
    elif re.search(r'\bright\b', command_lower):
        return 'right'
    elif re.search(r'\b(straight|forward|ahead)\b', command_lower):
        return 'straight'
    elif re.search(r'\b(stop|park|wait)\b', command_lower):
        return 'stop'
    else:
        return 'other'


def cosine_similarity(v1, v2):
    """Compute cosine similarity between two vectors."""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)


def main():
    print("=" * 60)
    print("DEBUG 4: Command Semantics in Hidden State")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    samples_per_group = 40  # Target samples per keyword group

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

    # First pass: classify all commands
    print("\nClassifying commands by keyword...")
    command_groups = {'left': [], 'right': [], 'straight': [], 'stop': [], 'other': []}

    for idx in range(len(dataset)):
        sample = dataset[int(idx)]
        keyword = classify_command_keyword(sample['command'])
        command_groups[keyword].append(idx)

    print("\nCommand distribution:")
    for keyword, indices in command_groups.items():
        print(f"  {keyword}: {len(indices)} samples")

    # Select balanced samples from each group
    np.random.seed(42)
    selected = {}
    keywords_to_analyze = ['left', 'right', 'straight']

    for keyword in keywords_to_analyze:
        available = command_groups[keyword]
        n_select = min(samples_per_group, len(available))
        selected[keyword] = np.random.choice(available, n_select, replace=False).tolist()
        print(f"Selected {n_select} samples for '{keyword}'")

    # Extract hidden states for selected samples
    hidden_states = {k: [] for k in keywords_to_analyze}
    commands_text = {k: [] for k in keywords_to_analyze}

    for keyword in keywords_to_analyze:
        print(f"\nExtracting hidden states for '{keyword}' commands...")
        for idx in tqdm(selected[keyword]):
            sample = dataset[int(idx)]
            hs = extract_hidden_state(vlm, processor, sample, device)
            hidden_states[keyword].append(hs)
            commands_text[keyword].append(sample['command'])

        hidden_states[keyword] = np.array(hidden_states[keyword])

    # ========================================
    # PART 1: Within-group and Between-group Similarity
    # ========================================
    print("\n" + "=" * 60)
    print("PART 1: Cosine Similarity Analysis")
    print("=" * 60)

    # Compute mean hidden state per group
    mean_hs = {k: np.mean(hidden_states[k], axis=0) for k in keywords_to_analyze}

    # Within-group similarity (how similar are samples with same keyword?)
    print("\nWithin-group cosine similarity:")
    within_sim = {}
    for keyword in keywords_to_analyze:
        sims = []
        hs_group = hidden_states[keyword]
        for i in range(len(hs_group)):
            for j in range(i + 1, len(hs_group)):
                sims.append(cosine_similarity(hs_group[i], hs_group[j]))
        within_sim[keyword] = np.mean(sims)
        print(f"  {keyword}: {within_sim[keyword]:.4f} (should be HIGH)")

    # Between-group similarity (how similar are samples with different keywords?)
    print("\nBetween-group cosine similarity:")
    between_sim = {}
    for k1 in keywords_to_analyze:
        for k2 in keywords_to_analyze:
            if k1 < k2:
                sims = []
                for hs1 in hidden_states[k1]:
                    for hs2 in hidden_states[k2]:
                        sims.append(cosine_similarity(hs1, hs2))
                key = f"{k1}-{k2}"
                between_sim[key] = np.mean(sims)
                print(f"  {key}: {between_sim[key]:.4f} (should be LOWER than within)")

    # Mean hidden state similarity
    print("\nMean hidden state similarity between groups:")
    for k1 in keywords_to_analyze:
        for k2 in keywords_to_analyze:
            if k1 < k2:
                sim = cosine_similarity(mean_hs[k1], mean_hs[k2])
                print(f"  {k1} vs {k2}: {sim:.4f}")

    # ========================================
    # PART 2: PCA Visualization
    # ========================================
    print("\n" + "=" * 60)
    print("PART 2: Dimensionality Reduction Visualization")
    print("=" * 60)

    # Combine all hidden states
    all_hs = np.vstack([hidden_states[k] for k in keywords_to_analyze])
    all_labels = []
    for k in keywords_to_analyze:
        all_labels.extend([k] * len(hidden_states[k]))

    # PCA
    print("\nRunning PCA...")
    pca = PCA(n_components=2)
    hs_pca = pca.fit_transform(all_hs)
    print(f"Explained variance ratio: {pca.explained_variance_ratio_}")

    # t-SNE
    print("\nRunning t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_hs) - 1))
    hs_tsne = tsne.fit_transform(all_hs)

    # ========================================
    # PART 3: Cluster Separation Metrics
    # ========================================
    print("\n" + "=" * 60)
    print("PART 3: Cluster Separation")
    print("=" * 60)

    # Compute centroid distance in PCA space
    centroids_pca = {}
    for keyword in keywords_to_analyze:
        mask = np.array(all_labels) == keyword
        centroids_pca[keyword] = np.mean(hs_pca[mask], axis=0)

    print("\nCentroid distances in PCA space:")
    for k1 in keywords_to_analyze:
        for k2 in keywords_to_analyze:
            if k1 < k2:
                dist = np.linalg.norm(centroids_pca[k1] - centroids_pca[k2])
                print(f"  {k1} vs {k2}: {dist:.4f}")

    # Compute within-group scatter
    print("\nWithin-group scatter in PCA space:")
    for keyword in keywords_to_analyze:
        mask = np.array(all_labels) == keyword
        scatter = np.mean(np.linalg.norm(hs_pca[mask] - centroids_pca[keyword], axis=1))
        print(f"  {keyword}: {scatter:.4f}")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    avg_within = np.mean(list(within_sim.values()))
    avg_between = np.mean(list(between_sim.values()))

    print(f"\nAverage within-group similarity: {avg_within:.4f}")
    print(f"Average between-group similarity: {avg_between:.4f}")
    print(f"Difference: {avg_within - avg_between:.4f}")

    if avg_within - avg_between < 0.02:
        print("\n⚠️  Groups are NOT well separated!")
        print("   Hidden state does NOT distinguish command keywords well.")
        print("   This explains why the model ignores direction commands.")
    elif avg_within - avg_between < 0.05:
        print("\n⚠️  Groups are WEAKLY separated.")
        print("   Hidden state has some keyword signal but it's weak.")
    else:
        print("\n✓ Groups ARE well separated.")
        print("   Hidden state encodes command keywords.")
        print("   Issue may be in MLP not using this information.")

    # ========================================
    # Save Visualization
    # ========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = {'left': 'blue', 'right': 'red', 'straight': 'green'}

    # PCA plot
    ax = axes[0]
    for keyword in keywords_to_analyze:
        mask = np.array(all_labels) == keyword
        ax.scatter(hs_pca[mask, 0], hs_pca[mask, 1],
                   c=colors[keyword], label=keyword, alpha=0.6, s=50)
        # Plot centroid
        ax.scatter(centroids_pca[keyword][0], centroids_pca[keyword][1],
                   c=colors[keyword], marker='x', s=200, linewidths=3)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('Hidden States by Command Keyword (PCA)')
    ax.legend()

    # t-SNE plot
    ax = axes[1]
    for keyword in keywords_to_analyze:
        mask = np.array(all_labels) == keyword
        ax.scatter(hs_tsne[mask, 0], hs_tsne[mask, 1],
                   c=colors[keyword], label=keyword, alpha=0.6, s=50)

    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title('Hidden States by Command Keyword (t-SNE)')
    ax.legend()

    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/04_command_semantics.png', dpi=150)
    print("\nSaved: debug/04_command_semantics.png")

    # Save example commands for reference
    print("\n" + "=" * 60)
    print("EXAMPLE COMMANDS")
    print("=" * 60)
    for keyword in keywords_to_analyze:
        print(f"\n{keyword.upper()} commands (first 5):")
        for cmd in commands_text[keyword][:5]:
            print(f"  - {cmd}")


if __name__ == "__main__":
    main()
