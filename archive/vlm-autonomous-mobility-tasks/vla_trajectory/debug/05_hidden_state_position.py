"""
Debug 5: Hidden State Position Comparison

Purpose: Is command info diluted at last token position?

Method:
- For 50 samples, extract hidden state at different positions:
  - Position A: Last token (current approach)
  - Position B: Last command token (before generation prompt)
  - Position C: Mean of all tokens
  - Position D: Mean of command tokens only
- For each position, train linear probe to predict direction
- Compare probe accuracy across positions
- If Position B or D has higher accuracy → command info is diluted at last token
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory')

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
from sklearn.linear_model import LogisticRegression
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


def extract_hidden_states_at_positions(vlm, processor, sample, device):
    """Extract hidden states at multiple positions for a sample."""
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
        hidden = outputs.hidden_states[-1][0]  # (seq_len, hidden_size)
        seq_len = hidden.shape[0]

    # Find token positions
    # The input structure is approximately:
    # [system tokens] [image tokens] [user text with command] [generation prompt]

    # Position A: Last token (current approach)
    last_pos = int(attention_mask.sum().item()) - 1
    hs_last = hidden[last_pos].float().cpu().numpy()

    # Position C: Mean of all tokens
    hs_mean_all = hidden[:last_pos + 1].float().mean(dim=0).cpu().numpy()

    # For finding command tokens, we need to decode and find boundaries
    # This is approximate - we look for patterns in the tokenized text

    # Get the tokenized text to find command position
    tokens = processor.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())

    # Find approximate command region (after "Command:" and before "Predict")
    # This is a heuristic - look for the command text in tokens
    command_text = sample['command'].lower()

    # Find token indices that might be part of the command
    # We'll use a simple heuristic: look for tokens after "command" and before "predict"
    command_start = None
    command_end = None

    for i, token in enumerate(tokens):
        if token is None:
            continue
        token_text = token.lower().replace('▁', '').replace('Ġ', '')
        if 'command' in token_text and command_start is None:
            command_start = i + 2  # Start after "Command:" tokens
        if 'predict' in token_text and command_start is not None:
            command_end = i - 1
            break

    # Fallback: use last 20% of tokens before generation prompt as "command region"
    if command_start is None or command_end is None or command_end <= command_start:
        # Approximate: last 15% of tokens (excluding generation prompt)
        gen_prompt_len = 10  # Approximate length of generation prompt
        command_region_len = max(20, (last_pos - gen_prompt_len) // 6)
        command_start = last_pos - gen_prompt_len - command_region_len
        command_end = last_pos - gen_prompt_len

    # Position B: Last command token (before generation prompt)
    hs_last_cmd = hidden[command_end].float().cpu().numpy()

    # Position D: Mean of command tokens
    cmd_tokens = hidden[command_start:command_end + 1]
    if cmd_tokens.shape[0] > 0:
        hs_mean_cmd = cmd_tokens.float().mean(dim=0).cpu().numpy()
    else:
        hs_mean_cmd = hs_last_cmd  # Fallback

    return {
        'last_token': hs_last,
        'last_cmd_token': hs_last_cmd,
        'mean_all': hs_mean_all,
        'mean_cmd': hs_mean_cmd,
        'seq_len': seq_len,
        'cmd_start': command_start,
        'cmd_end': command_end
    }


def main():
    print("=" * 60)
    print("DEBUG 5: Hidden State Position Comparison")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    num_samples = 100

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

    # Collect hidden states at different positions
    positions = ['last_token', 'last_cmd_token', 'mean_all', 'mean_cmd']
    hidden_states = {pos: [] for pos in positions}
    directions = []
    seq_lengths = []

    for idx in tqdm(indices, desc="Extracting hidden states"):
        sample = dataset[int(idx)]

        # Extract hidden states at all positions
        hs_dict = extract_hidden_states_at_positions(vlm, processor, sample, device)

        for pos in positions:
            hidden_states[pos].append(hs_dict[pos])

        # Get direction label
        gt_traj = sample["trajectory_array"].numpy()
        directions.append(classify_direction(gt_traj))

        seq_lengths.append(hs_dict['seq_len'])

    for pos in positions:
        hidden_states[pos] = np.array(hidden_states[pos])
    directions = np.array(directions)

    # ========================================
    # Sequence Length Statistics
    # ========================================
    print("\n" + "=" * 60)
    print("Sequence Length Statistics")
    print("=" * 60)
    print(f"Mean sequence length: {np.mean(seq_lengths):.0f}")
    print(f"Min sequence length: {np.min(seq_lengths)}")
    print(f"Max sequence length: {np.max(seq_lengths)}")

    # ========================================
    # Linear Probes for Each Position
    # ========================================
    print("\n" + "=" * 60)
    print("Linear Probe Accuracy at Each Position")
    print("=" * 60)

    position_names = {
        'last_token': 'Last Token (current)',
        'last_cmd_token': 'Last Command Token',
        'mean_all': 'Mean All Tokens',
        'mean_cmd': 'Mean Command Tokens'
    }

    results = {}
    scaler = StandardScaler()

    for pos in positions:
        hs = hidden_states[pos]
        hs_scaled = scaler.fit_transform(hs)

        clf = LogisticRegression(max_iter=1000, random_state=42)
        scores = cross_val_score(clf, hs_scaled, directions, cv=5, scoring='accuracy')

        results[pos] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'scores': scores
        }

        print(f"\n{position_names[pos]}:")
        print(f"  5-fold CV Accuracy: {results[pos]['mean']:.1%} ± {results[pos]['std']:.1%}")

    # ========================================
    # Comparison
    # ========================================
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)

    # Sort by accuracy
    sorted_positions = sorted(positions, key=lambda p: results[p]['mean'], reverse=True)

    print("\nRanking by direction classification accuracy:")
    for i, pos in enumerate(sorted_positions):
        print(f"  {i+1}. {position_names[pos]}: {results[pos]['mean']:.1%}")

    best_pos = sorted_positions[0]
    current_pos = 'last_token'

    print(f"\nBest position: {position_names[best_pos]} ({results[best_pos]['mean']:.1%})")
    print(f"Current position: {position_names[current_pos]} ({results[current_pos]['mean']:.1%})")

    improvement = results[best_pos]['mean'] - results[current_pos]['mean']

    # ========================================
    # Hidden State Similarity Across Positions
    # ========================================
    print("\n" + "=" * 60)
    print("Hidden State Similarity Across Positions")
    print("=" * 60)

    # Compute average cosine similarity between positions
    from numpy.linalg import norm

    print("\nCosine similarity between positions (averaged over samples):")
    for i, pos1 in enumerate(positions):
        for j, pos2 in enumerate(positions):
            if i < j:
                sims = []
                for k in range(len(directions)):
                    v1 = hidden_states[pos1][k]
                    v2 = hidden_states[pos2][k]
                    sim = np.dot(v1, v2) / (norm(v1) * norm(v2) + 1e-8)
                    sims.append(sim)
                avg_sim = np.mean(sims)
                print(f"  {position_names[pos1][:15]:15s} vs {position_names[pos2][:15]:15s}: {avg_sim:.4f}")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    if improvement > 0.05:
        print(f"\n⚠️  Current position (last token) is NOT optimal!")
        print(f"   {position_names[best_pos]} achieves {improvement:.1%} higher accuracy.")
        print(f"   Command info may be diluted at the last token position.")
        print(f"\n   RECOMMENDATION: Try extracting hidden state at '{best_pos}'")
    elif improvement > 0.02:
        print(f"\n⚠️  Current position is slightly suboptimal.")
        print(f"   {position_names[best_pos]} achieves {improvement:.1%} higher accuracy.")
    else:
        print(f"\n✓ Current position (last token) is optimal or near-optimal.")
        print(f"   The issue is not with token position selection.")

    baseline_acc = 1.0 / 3  # Random chance for 3 classes
    best_acc = results[best_pos]['mean']

    if best_acc < 0.45:
        print(f"\n⚠️  Even the best position has low accuracy ({best_acc:.1%})!")
        print(f"   Direction info may not be well-encoded in hidden states at any position.")
    elif best_acc < 0.55:
        print(f"\n⚠️  Best position has moderate accuracy ({best_acc:.1%}).")
        print(f"   Some direction info is present but weak.")
    else:
        print(f"\n✓ Direction info IS present in hidden states ({best_acc:.1%} accuracy).")

    # ========================================
    # Save Visualization
    # ========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Accuracy comparison
    ax = axes[0]
    pos_labels = [position_names[p] for p in positions]
    accuracies = [results[p]['mean'] for p in positions]
    stds = [results[p]['std'] for p in positions]

    colors = ['green' if p == best_pos else 'blue' if p == 'last_token' else 'gray' for p in positions]
    bars = ax.bar(range(len(positions)), accuracies, yerr=stds, capsize=5, color=colors)
    ax.axhline(y=baseline_acc, color='red', linestyle='--', label=f'Random ({baseline_acc:.1%})')
    ax.set_xticks(range(len(positions)))
    ax.set_xticklabels(pos_labels, rotation=15, ha='right')
    ax.set_ylabel('Direction Classification Accuracy')
    ax.set_title('Linear Probe Accuracy at Different Token Positions')
    ax.legend()
    ax.set_ylim(0, 1)

    # Annotate bars
    for i, (acc, std) in enumerate(zip(accuracies, stds)):
        ax.annotate(f'{acc:.1%}', xy=(i, acc + std + 0.02), ha='center', fontsize=9)

    # Plot 2: Hidden state variance comparison
    ax = axes[1]
    variances = [np.mean(np.var(hidden_states[p], axis=0)) for p in positions]
    ax.bar(range(len(positions)), variances, color='purple', alpha=0.7)
    ax.set_xticks(range(len(positions)))
    ax.set_xticklabels(pos_labels, rotation=15, ha='right')
    ax.set_ylabel('Mean Per-Dimension Variance')
    ax.set_title('Hidden State Variance at Different Positions')

    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/05_hidden_state_position.png', dpi=150)
    print("\nSaved: debug/05_hidden_state_position.png")


if __name__ == "__main__":
    main()
