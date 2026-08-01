"""
Demo Script for MLP Trajectory VLA

Similar to demo.py but for MLP-based model instead of text-based.

Usage:
    python demo_mlp.py --checkpoint /path/to/checkpoint --output demo.mp4
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from tqdm import tqdm
from pathlib import Path
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

from dataset_mlp import Talk2CarTrajectoryMLPDataset
from model_mlp import TrajectoryMLP, compute_ade, compute_fde


def load_model(checkpoint_path: str):
    """Load VLM + MLP from checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load base VLM with 4-bit quantization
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

    # Load LoRA adapter
    lora_path = os.path.join(checkpoint_path, "vlm_lora")
    vlm = PeftModel.from_pretrained(base_vlm, lora_path)
    vlm.eval()

    # Load MLP
    mlp = TrajectoryMLP(hidden_size=2048, num_waypoints=20)
    mlp_path = os.path.join(checkpoint_path, "trajectory_mlp.pt")
    mlp.load_state_dict(torch.load(mlp_path, map_location="cpu"))

    device = next(vlm.parameters()).device
    mlp = mlp.to(device=device, dtype=torch.float32)
    mlp.eval()

    print("Model loaded!")
    return vlm, mlp, device


def predict_trajectory(vlm, mlp, processor, sample, device):
    """Run inference to get trajectory prediction."""
    # Prepare input - MUST match training prompt format exactly!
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

    # Move to device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    pixel_values = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
    image_grid_thw = inputs.get("image_grid_thw")
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device)

    # Forward pass
    with torch.no_grad():
        outputs = vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
        )

        # Extract last token hidden state
        hidden = outputs.hidden_states[-1]
        last_pos = attention_mask.sum(dim=1) - 1
        hidden_state = hidden[0, int(last_pos[0].item()), :].float()

        # Predict trajectory (V2 returns dict with "trajectory" and "direction_logits")
        mlp_output = mlp(hidden_state.unsqueeze(0))
        pred = mlp_output["trajectory"]  # (1, 20, 2)

    return pred[0].cpu().numpy()  # (20, 2) normalized


def draw_trajectory(image, trajectory_meters, color, ego_pixels, pixels_per_meter=10.0):
    """Draw trajectory on BEV image."""
    img = image.copy()
    draw = ImageDraw.Draw(img)

    points = []
    for x_m, y_m in trajectory_meters:
        px = int(ego_pixels[0] + x_m * pixels_per_meter)
        py = int(ego_pixels[1] + y_m * pixels_per_meter)
        points.append((px, py))

    # Draw line
    for i in range(len(points) - 1):
        draw.line([points[i], points[i+1]], fill=color, width=4)

    # Draw points
    for i, (px, py) in enumerate(points):
        r = 5 if i == 0 or i == len(points) - 1 else 2
        draw.ellipse([(px-r, py-r), (px+r, py+r)], fill=color)

    return img


def create_frame(frontal, topdown, pred_m, gt_m, command, ade, fde, idx, ego_pixels):
    """Create visualization frame."""
    frame = Image.new('RGB', (1600, 900), (30, 30, 30))
    draw = ImageDraw.Draw(frame)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except:
        font = small_font = ImageFont.load_default()

    # Header
    draw.text((15, 10), f"MLP Trajectory VLA - Sample {idx}", fill=(255, 255, 255), font=font)

    # Images
    img_h = 650
    img_w = 780

    frontal_resized = frontal.resize((img_w, img_h))
    frame.paste(frontal_resized, (15, 50))

    # Draw trajectories on BEV
    topdown_viz = draw_trajectory(topdown, gt_m, (0, 255, 0), ego_pixels)
    topdown_viz = draw_trajectory(topdown_viz, pred_m, (255, 128, 0), ego_pixels)
    topdown_resized = topdown_viz.resize((img_w, img_h))
    frame.paste(topdown_resized, (805, 50))

    # Footer
    cmd_text = f'Command: "{command[:80]}..."' if len(command) > 80 else f'Command: "{command}"'
    draw.text((15, 720), cmd_text, fill=(255, 255, 200), font=small_font)

    color = (100, 255, 100) if ade < 5.0 else (255, 255, 100) if ade < 7.0 else (255, 100, 100)
    draw.text((15, 750), f"ADE: {ade:.2f}m | FDE: {fde:.2f}m", fill=color, font=font)

    # Legend
    draw.rectangle([(1300, 720), (1330, 740)], fill=(0, 255, 0))
    draw.text((1340, 718), "GT", fill=(200, 200, 200), font=small_font)
    draw.rectangle([(1400, 720), (1430, 740)], fill=(255, 128, 0))
    draw.text((1440, 718), "Pred", fill=(200, 200, 200), font=small_font)

    draw.text((15, 780), "Baseline: ADE=5.01m, FDE=8.46m", fill=(100, 100, 100), font=small_font)

    return np.array(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="demo_mlp.mp4")
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--data_root", type=str, default="/extra-volume-300gb/datasets/talk2car_trajectory/data")
    args = parser.parse_args()

    # Load model
    vlm, mlp, device = load_model(args.checkpoint)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True)

    # Load dataset
    dataset = Talk2CarTrajectoryMLPDataset(
        data_root=args.data_root,
        split="val",
        num_waypoints=20,
        processor=None,
        use_ego_centric=True,
        normalize_range=100.0,
    )
    print(f"Dataset: {len(dataset)} samples")

    # Select samples
    np.random.seed(42)
    indices = np.random.choice(len(dataset), min(args.num_samples, len(dataset)), replace=False)

    # Create video
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(args.output, fourcc, 0.5, (1600, 900))

    frames_dir = Path(args.output).parent / "demo_mlp_frames"
    frames_dir.mkdir(exist_ok=True)

    all_ade, all_fde = [], []

    for i, idx in enumerate(tqdm(indices, desc="Generating")):
        sample = dataset[idx]

        # Predict
        pred_norm = predict_trajectory(vlm, mlp, processor, sample, device)
        gt_norm = sample["trajectory_array"].numpy()

        # Convert to meters
        pred_m = pred_norm * 100.0
        gt_m = gt_norm * 100.0

        # Metrics
        ade = compute_ade(pred_m, gt_m)
        fde = compute_fde(pred_m, gt_m)
        all_ade.append(ade)
        all_fde.append(fde)

        # Create frame
        frame = create_frame(
            sample["frontal_image"],
            sample["topdown_image"],
            pred_m, gt_m,
            sample["command"],
            ade, fde, idx,
            tuple(sample["ego_center_pixels"])
        )

        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video.write(frame_bgr)
        cv2.imwrite(str(frames_dir / f"frame_{i:03d}.png"), frame_bgr)

        print(f"  Sample {idx}: ADE={ade:.2f}m, FDE={fde:.2f}m")

    video.release()

    # Summary
    print(f"\n{'='*50}")
    print(f"Video: {args.output}")
    print(f"Avg ADE: {np.mean(all_ade):.2f}m, Avg FDE: {np.mean(all_fde):.2f}m")
    print(f"Baseline: ADE=5.01m, FDE=8.46m")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
