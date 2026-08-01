"""
Debug 1: Direction Classification Accuracy

Purpose: Does the model understand left/right/straight commands?

Method:
- For 200 validation samples
- Classify GT direction (left/straight/right based on Y endpoint)
- Classify Pred direction (same logic)
- Compute accuracy and confusion matrix
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory')

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from dataset_mlp import Talk2CarTrajectoryMLPDataset
from model_mlp import TrajectoryMLP


def classify_direction(trajectory, threshold=0.02):
    """Classify trajectory direction based on Y endpoint.

    In ego-centric coordinates:
    - Negative Y = LEFT turn
    - Positive Y = RIGHT turn
    - Near zero Y = STRAIGHT
    """
    y_end = trajectory[-1, 1]  # Last waypoint Y coordinate

    if y_end < -threshold:
        return 'left'
    elif y_end > threshold:
        return 'right'
    else:
        return 'straight'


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
    print("DEBUG 1: Direction Classification Accuracy")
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

    # Sample indices
    np.random.seed(42)
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    # Collect results
    gt_directions = []
    pred_directions = []
    commands = []

    for idx in tqdm(indices, desc="Evaluating"):
        sample = dataset[int(idx)]

        # Get GT direction
        gt_traj = sample["trajectory_array"].numpy()
        gt_dir = classify_direction(gt_traj)
        gt_directions.append(gt_dir)

        # Get prediction direction
        pred_traj = predict(vlm, mlp, processor, sample, device)
        pred_dir = classify_direction(pred_traj)
        pred_directions.append(pred_dir)

        commands.append(sample["command"])

    # Compute metrics
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    # Overall accuracy
    correct = sum(1 for g, p in zip(gt_directions, pred_directions) if g == p)
    accuracy = correct / len(gt_directions)
    print(f"\nOverall Direction Accuracy: {accuracy:.1%} ({correct}/{len(gt_directions)})")

    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    for direction in ['left', 'straight', 'right']:
        gt_count = sum(1 for g in gt_directions if g == direction)
        correct_count = sum(1 for g, p in zip(gt_directions, pred_directions) if g == direction and p == direction)
        if gt_count > 0:
            print(f"  {direction}: {correct_count}/{gt_count} = {correct_count/gt_count:.1%}")

    # Confusion matrix
    labels = ['left', 'straight', 'right']
    cm = confusion_matrix(gt_directions, pred_directions, labels=labels)

    print("\nConfusion Matrix:")
    print("              Predicted")
    print("              left  straight  right")
    print(f"GT left      {cm[0,0]:5d}    {cm[0,1]:5d}   {cm[0,2]:5d}")
    print(f"GT straight  {cm[1,0]:5d}    {cm[1,1]:5d}   {cm[1,2]:5d}")
    print(f"GT right     {cm[2,0]:5d}    {cm[2,1]:5d}   {cm[2,2]:5d}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(gt_directions, pred_directions, labels=labels))

    # Prediction distribution
    print("\nPrediction Distribution:")
    for direction in ['left', 'straight', 'right']:
        count = sum(1 for p in pred_directions if p == direction)
        print(f"  {direction}: {count} ({count/len(pred_directions):.1%})")

    print("\nGT Distribution:")
    for direction in ['left', 'straight', 'right']:
        count = sum(1 for g in gt_directions if g == direction)
        print(f"  {direction}: {count} ({count/len(gt_directions):.1%})")

    # Save confusion matrix plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Direction')
    plt.ylabel('Ground Truth Direction')
    plt.title(f'Direction Confusion Matrix\nAccuracy: {accuracy:.1%}')
    plt.tight_layout()
    plt.savefig('/home/ubuntu/vlm-autonomous-mobility/tasks/vla_trajectory/debug/01_confusion_matrix.png', dpi=150)
    print("\nSaved: debug/01_confusion_matrix.png")

    # Key finding
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)
    if accuracy < 0.4:
        print("Model direction accuracy is VERY LOW (<40%).")
        print("The model likely doesn't understand directional commands.")
    elif accuracy < 0.6:
        print("Model direction accuracy is LOW (40-60%).")
        print("The model has some direction understanding but is unreliable.")
    else:
        print("Model direction accuracy is ACCEPTABLE (>60%).")
        print("The model understands directions to some extent.")


if __name__ == "__main__":
    main()
