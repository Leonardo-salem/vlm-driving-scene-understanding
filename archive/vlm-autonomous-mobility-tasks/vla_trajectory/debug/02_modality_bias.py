"""
Debug 2: Modality Bias Test

Purpose: Does the model use BOTH images AND commands?

Method:
- Test A: Same command, random different images → predictions should differ
- Test B: Same images, different commands → predictions should differ
- If predictions are similar in either test → model ignores that modality
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory')

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
import matplotlib.pyplot as plt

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

    mlp = TrajectoryMLP(hidden_size=2048, num_waypoints=20)
    mlp_path = os.path.join(checkpoint_path, "trajectory_mlp.pt")
    mlp.load_state_dict(torch.load(mlp_path, map_location="cpu"))

    device = next(vlm.parameters()).device
    mlp = mlp.to(device=device, dtype=torch.float32)
    mlp.eval()

    return vlm, mlp, device


def predict_with_inputs(vlm, mlp, processor, frontal_img, topdown_img, command, device):
    """Get model prediction for specific inputs."""
    system_msg = (
        "You are an autonomous driving trajectory predictor. "
        "Given images and a command, output the trajectory as coordinates."
    )
    user_text = (
        f"Frontal view and bird's-eye view of a driving scene.\n"
        f"Command: \"{command}\"\n"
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
    inputs = processor(text=[text], images=[frontal_img, topdown_img], return_tensors="pt")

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


def compute_trajectory_distance(traj1, traj2):
    """Compute average point-wise distance between two trajectories."""
    return np.mean(np.sqrt(np.sum((traj1 - traj2) ** 2, axis=1)))


def main():
    print("=" * 60)
    print("DEBUG 2: Modality Bias Test")
    print("=" * 60)

    checkpoint = "/extra-volume-300gb/models/qwen25vl-trajectory-mlp-fixed/best_model"
    num_tests = 30  # Number of test pairs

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

    # ========================================
    # TEST A: Same command, different images
    # ========================================
    print("\n" + "=" * 60)
    print("TEST A: Same command, different images")
    print("(If model uses images, predictions should DIFFER)")
    print("=" * 60)

    image_swap_distances = []

    for i in tqdm(range(num_tests), desc="Testing image sensitivity"):
        # Pick two random samples
        idx1, idx2 = np.random.choice(len(dataset), 2, replace=False)
        sample1 = dataset[int(idx1)]
        sample2 = dataset[int(idx2)]

        # Prediction 1: sample1's images + sample1's command
        pred1 = predict_with_inputs(
            vlm, mlp, processor,
            sample1["frontal_image"], sample1["topdown_image"],
            sample1["command"], device
        )

        # Prediction 2: sample2's images + sample1's command (SAME command)
        pred2 = predict_with_inputs(
            vlm, mlp, processor,
            sample2["frontal_image"], sample2["topdown_image"],
            sample1["command"], device
        )

        dist = compute_trajectory_distance(pred1, pred2)
        image_swap_distances.append(dist)

    print(f"\nWhen images change (same command):")
    print(f"  Mean trajectory distance: {np.mean(image_swap_distances):.4f}")
    print(f"  Std trajectory distance:  {np.std(image_swap_distances):.4f}")
    print(f"  Min trajectory distance:  {np.min(image_swap_distances):.4f}")
    print(f"  Max trajectory distance:  {np.max(image_swap_distances):.4f}")

    # ========================================
    # TEST B: Same images, different commands
    # ========================================
    print("\n" + "=" * 60)
    print("TEST B: Same images, different commands")
    print("(If model uses commands, predictions should DIFFER)")
    print("=" * 60)

    # Create diverse command pairs
    command_pairs = [
        ("Turn left at the intersection", "Turn right at the intersection"),
        ("Go straight ahead", "Turn left now"),
        ("Stop at the crosswalk", "Continue driving forward"),
        ("Park on the right side", "Park on the left side"),
        ("Follow the car ahead", "Overtake the car ahead"),
    ]

    command_swap_distances = []

    for i in tqdm(range(num_tests), desc="Testing command sensitivity"):
        # Pick a random sample for images
        idx = np.random.choice(len(dataset))
        sample = dataset[int(idx)]

        # Pick a random command pair
        cmd1, cmd2 = command_pairs[i % len(command_pairs)]

        # Prediction 1: same images + command 1
        pred1 = predict_with_inputs(
            vlm, mlp, processor,
            sample["frontal_image"], sample["topdown_image"],
            cmd1, device
        )

        # Prediction 2: same images + command 2
        pred2 = predict_with_inputs(
            vlm, mlp, processor,
            sample["frontal_image"], sample["topdown_image"],
            cmd2, device
        )

        dist = compute_trajectory_distance(pred1, pred2)
        command_swap_distances.append(dist)

    print(f"\nWhen commands change (same images):")
    print(f"  Mean trajectory distance: {np.mean(command_swap_distances):.4f}")
    print(f"  Std trajectory distance:  {np.std(command_swap_distances):.4f}")
    print(f"  Min trajectory distance:  {np.min(command_swap_distances):.4f}")
    print(f"  Max trajectory distance:  {np.max(command_swap_distances):.4f}")

    # ========================================
    # TEST C: Baseline - same inputs
    # ========================================
    print("\n" + "=" * 60)
    print("TEST C: Baseline - identical inputs (should be ~0)")
    print("=" * 60)

    baseline_distances = []

    for i in tqdm(range(10), desc="Testing baseline"):
        idx = np.random.choice(len(dataset))
        sample = dataset[int(idx)]

        pred1 = predict_with_inputs(
            vlm, mlp, processor,
            sample["frontal_image"], sample["topdown_image"],
            sample["command"], device
        )

        pred2 = predict_with_inputs(
            vlm, mlp, processor,
            sample["frontal_image"], sample["topdown_image"],
            sample["command"], device
        )

        dist = compute_trajectory_distance(pred1, pred2)
        baseline_distances.append(dist)

    print(f"\nBaseline (identical inputs):")
    print(f"  Mean trajectory distance: {np.mean(baseline_distances):.6f}")

    # ========================================
    # ANALYSIS
    # ========================================
    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)

    img_mean = np.mean(image_swap_distances)
    cmd_mean = np.mean(command_swap_distances)
    baseline_mean = np.mean(baseline_distances)

    print(f"\n                  Mean Distance")
    print(f"Baseline:         {baseline_mean:.4f}")
    print(f"Image change:     {img_mean:.4f}")
    print(f"Command change:   {cmd_mean:.4f}")

    # Threshold for "significant" difference (more than 5x baseline noise)
    threshold = max(0.01, baseline_mean * 5)

    print(f"\nThreshold for significant change: {threshold:.4f}")

    if img_mean > threshold:
        print(f"\n✓ Model IS sensitive to IMAGES (distance {img_mean:.4f} > {threshold:.4f})")
    else:
        print(f"\n✗ Model IGNORES IMAGES (distance {img_mean:.4f} ≤ {threshold:.4f})")

    if cmd_mean > threshold:
        print(f"✓ Model IS sensitive to COMMANDS (distance {cmd_mean:.4f} > {threshold:.4f})")
    else:
        print(f"✗ Model IGNORES COMMANDS (distance {cmd_mean:.4f} ≤ {threshold:.4f})")

    # ========================================
    # KEY FINDING
    # ========================================
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)

    if img_mean <= threshold and cmd_mean <= threshold:
        print("Model ignores BOTH images and commands!")
        print("It produces nearly constant output regardless of input.")
    elif img_mean <= threshold:
        print("Model ignores IMAGES but responds to commands.")
        print("This is a visual grounding failure.")
    elif cmd_mean <= threshold:
        print("Model ignores COMMANDS but responds to images.")
        print("This is a language understanding failure.")
    else:
        print("Model responds to both images and commands.")
        print("The issue may be in HOW it combines them, not WHETHER it uses them.")

    # Save visualization
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    categories = ['Baseline\n(same inputs)', 'Image Change\n(same command)', 'Command Change\n(same images)']
    means = [baseline_mean, img_mean, cmd_mean]
    stds = [np.std(baseline_distances), np.std(image_swap_distances), np.std(command_swap_distances)]

    bars = ax.bar(categories, means, yerr=stds, capsize=5, color=['gray', 'blue', 'orange'])
    ax.axhline(y=threshold, color='red', linestyle='--', label=f'Significance threshold ({threshold:.4f})')
    ax.set_ylabel('Mean Trajectory Distance')
    ax.set_title('Modality Bias Test: Does the Model Use Images and Commands?')
    ax.legend()

    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/02_modality_bias.png', dpi=150)
    print("\nSaved: debug/02_modality_bias.png")


if __name__ == "__main__":
    main()
