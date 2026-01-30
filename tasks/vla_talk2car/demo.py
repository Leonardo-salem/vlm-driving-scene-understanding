"""
Demo script for Talk2Car-Trajectory VLA model.

Creates a video visualization showing:
- Top-down view with predicted trajectory (blue) and ground truth (green)
- Frontal camera view
- Natural language command
- Metrics (ADE, FDE)
"""

import os
import sys
import argparse
import json
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from tqdm import tqdm
from transformers import AutoProcessor

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tasks.vla_talk2car.dataset import Talk2CarTrajectoryDataset
from tasks.vla_talk2car.model import Qwen25VL_VLA, compute_ade, compute_fde


def load_model(
    checkpoint_path: str,
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    use_autoregressive: bool = True,
    gru_hidden_dim: int = 256,
    num_gru_layers: int = 2,
):
    """Load model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")

    # Initialize model
    model = Qwen25VL_VLA(
        model_name=model_name,
        num_waypoints=20,
        lora_r=64,
        lora_alpha=128,
        freeze_vision=True,
        use_autoregressive=use_autoregressive,
        gru_hidden_dim=gru_hidden_dim,
        num_gru_layers=num_gru_layers,
    )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()
    return model


def draw_trajectory(image: Image.Image, trajectory: np.ndarray, color: tuple,
                    width: int = 3, label: str = None) -> Image.Image:
    """
    Draw trajectory on image.

    Args:
        image: PIL Image (top-down view, 1200x800)
        trajectory: Normalized trajectory (N, 2) in [0, 1]
        color: RGB tuple
        width: Line width
        label: Optional label for the trajectory
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)

    # Convert normalized coordinates to pixel coordinates
    h, w = img.size[1], img.size[0]
    points = trajectory * np.array([w, h])
    points = points.astype(int)

    # Draw trajectory line
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        draw.line([(x1, y1), (x2, y2)], fill=color, width=width)

    # Draw waypoints as circles
    for i, (x, y) in enumerate(points):
        r = 4 if i == 0 or i == len(points) - 1 else 2
        draw.ellipse([(x-r, y-r), (x+r, y+r)], fill=color, outline=color)

    # Draw start and end markers
    if len(points) > 0:
        # Start marker (square)
        x, y = points[0]
        draw.rectangle([(x-6, y-6), (x+6, y+6)], outline=color, width=2)

        # End marker (diamond)
        x, y = points[-1]
        draw.polygon([(x, y-8), (x+8, y), (x, y+8), (x-8, y)], outline=color, width=2)

    # Draw label
    if label:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except:
            font = ImageFont.load_default()

        # Position label near start of trajectory
        if len(points) > 0:
            x, y = points[0]
            draw.text((x + 10, y - 20), label, fill=color, font=font)

    return img


def create_visualization_frame(
    frontal_img: Image.Image,
    topdown_img: Image.Image,
    pred_traj: np.ndarray,
    gt_traj: np.ndarray,
    command: str,
    ade: float,
    fde: float,
    sample_idx: int,
    frame_size: tuple = (1920, 1080)
) -> np.ndarray:
    """
    Create a single visualization frame.

    Layout:
    +-------------------+-------------------+
    |                   |                   |
    |   Frontal View    |   Top-Down View   |
    |                   |   (with trajs)    |
    |                   |                   |
    +-------------------+-------------------+
    |           Command and Metrics          |
    +----------------------------------------+
    """
    frame_w, frame_h = frame_size

    # Create blank frame
    frame = Image.new('RGB', (frame_w, frame_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(frame)

    # Load fonts
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        text_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        cmd_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        title_font = text_font = cmd_font = ImageFont.load_default()

    # Calculate layout
    margin = 20
    header_h = 50
    footer_h = 120
    img_area_h = frame_h - header_h - footer_h - margin * 2
    img_area_w = (frame_w - margin * 3) // 2

    # Header
    draw.text((margin, margin), f"Talk2Car-Trajectory VLA Demo - Sample {sample_idx}",
              fill=(255, 255, 255), font=title_font)

    # Resize and paste frontal image
    frontal_resized = frontal_img.resize((img_area_w, img_area_h), Image.Resampling.LANCZOS)
    frame.paste(frontal_resized, (margin, header_h + margin))
    draw.text((margin, header_h + margin + img_area_h + 5), "Frontal View",
              fill=(200, 200, 200), font=text_font)

    # Draw trajectories on top-down image
    topdown_with_traj = draw_trajectory(topdown_img, gt_traj, color=(0, 255, 0), width=4, label="GT")
    topdown_with_traj = draw_trajectory(topdown_with_traj, pred_traj, color=(0, 150, 255), width=4, label="Pred")

    # Resize and paste top-down image
    topdown_resized = topdown_with_traj.resize((img_area_w, img_area_h), Image.Resampling.LANCZOS)
    frame.paste(topdown_resized, (margin * 2 + img_area_w, header_h + margin))
    draw.text((margin * 2 + img_area_w, header_h + margin + img_area_h + 5), "Top-Down View",
              fill=(200, 200, 200), font=text_font)

    # Footer with command and metrics
    footer_y = frame_h - footer_h

    # Command text (with wrapping)
    cmd_text = f'Command: "{command}"'
    # Simple word wrap
    max_chars = 100
    if len(cmd_text) > max_chars:
        words = cmd_text.split()
        lines = []
        current_line = ""
        for word in words:
            if len(current_line) + len(word) + 1 <= max_chars:
                current_line += (" " if current_line else "") + word
            else:
                lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)
        cmd_text = "\n".join(lines[:2])  # Max 2 lines

    draw.text((margin, footer_y + 10), cmd_text, fill=(255, 255, 200), font=cmd_font)

    # Metrics
    metrics_text = f"ADE: {ade:.2f}m  |  FDE: {fde:.2f}m"
    draw.text((margin, footer_y + 70), metrics_text, fill=(100, 255, 100), font=title_font)

    # Legend
    legend_x = frame_w - 250
    draw.rectangle([(legend_x, footer_y + 10), (legend_x + 30, footer_y + 25)], fill=(0, 255, 0))
    draw.text((legend_x + 40, footer_y + 8), "Ground Truth", fill=(200, 200, 200), font=text_font)
    draw.rectangle([(legend_x, footer_y + 35), (legend_x + 30, footer_y + 50)], fill=(0, 150, 255))
    draw.text((legend_x + 40, footer_y + 33), "Prediction", fill=(200, 200, 200), font=text_font)

    # Convert to numpy array for video
    return np.array(frame)


def run_inference(model, processor, sample, device):
    """Run inference on a single sample."""
    # Process sample
    images = sample["images"]
    command = sample["command"]
    gt_traj = sample["trajectory"].numpy()

    # Build content for VLM
    content = []
    content.append({"type": "image", "image": images[0]})  # frontal
    content.append({"type": "image", "image": images[1]})  # top-down
    content.append({
        "type": "text",
        "text": f"The first image shows the frontal camera view from the ego vehicle. The second image shows the bird's eye view (top-down) of the same scene.\n\nCommand: \"{command}\"\n\nPredict the trajectory waypoints (x, y coordinates in the top-down view) for the ego vehicle to execute this command. Output the trajectory as a list of 20 waypoints."
    })

    messages = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)

    # Move to device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    pixel_values = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
    image_grid_thw = inputs.get("image_grid_thw")
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device)

    # Forward pass
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )

    pred_traj = outputs["trajectory"].cpu().numpy()[0]  # (20, 2)

    # Compute metrics
    pred_tensor = torch.tensor(pred_traj).unsqueeze(0)
    gt_tensor = torch.tensor(gt_traj).unsqueeze(0)
    ade = compute_ade(pred_tensor, gt_tensor).item()
    fde = compute_fde(pred_tensor, gt_tensor).item()

    return pred_traj, gt_traj, ade, fde


def create_demo_video(
    checkpoint_path: str,
    data_root: str,
    output_path: str,
    num_samples: int = 10,
    fps: int = 1,
    split: str = "test",
    use_autoregressive: bool = True,
    gru_hidden_dim: int = 256,
    num_gru_layers: int = 2,
):
    """Create demo video with trajectory visualizations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = load_model(
        checkpoint_path,
        use_autoregressive=use_autoregressive,
        gru_hidden_dim=gru_hidden_dim,
        num_gru_layers=num_gru_layers,
    )
    model = model.to(device)

    # Load processor
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True)

    # Load dataset (without processor for raw access)
    dataset = Talk2CarTrajectoryDataset(
        data_root=data_root,
        split=split,
        num_waypoints=20,
        processor=None,  # We'll process manually
        unrolled=True,
        use_frontal=True,
        use_top_down=True,
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Creating demo with {num_samples} samples...")

    # Select random samples
    np.random.seed(42)
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    # Create video writer
    frame_size = (1920, 1080)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)

    # Also save individual frames
    frames_dir = Path(output_path).parent / "demo_frames"
    frames_dir.mkdir(exist_ok=True)

    total_ade = 0
    total_fde = 0

    for i, idx in enumerate(tqdm(indices, desc="Generating frames")):
        sample = dataset[idx]

        # Run inference
        pred_traj, gt_traj, ade, fde = run_inference(model, processor, sample, device)
        total_ade += ade
        total_fde += fde

        # Get images
        frontal_img = sample["images"][0]
        topdown_img = sample["images"][1]
        command = sample["command"]

        # Create frame
        frame = create_visualization_frame(
            frontal_img=frontal_img,
            topdown_img=topdown_img,
            pred_traj=pred_traj,
            gt_traj=gt_traj,
            command=command,
            ade=ade,
            fde=fde,
            sample_idx=idx,
            frame_size=frame_size,
        )

        # Save frame
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)

        # Save individual frame
        frame_path = frames_dir / f"frame_{i:03d}_sample_{idx}.png"
        cv2.imwrite(str(frame_path), frame_bgr)

        print(f"  Sample {idx}: ADE={ade:.2f}m, FDE={fde:.2f}m")

    video_writer.release()

    # Print summary
    avg_ade = total_ade / num_samples
    avg_fde = total_fde / num_samples

    print(f"\n{'='*50}")
    print(f"Demo video saved to: {output_path}")
    print(f"Individual frames saved to: {frames_dir}")
    print(f"\nAverage metrics over {num_samples} samples:")
    print(f"  ADE: {avg_ade:.2f}m")
    print(f"  FDE: {avg_fde:.2f}m")
    print(f"  CNN Baseline ADE: 5.01m")
    print(f"{'='*50}")

    return avg_ade, avg_fde


def main():
    parser = argparse.ArgumentParser(description="Create demo video for VLA trajectory prediction")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--data_root", type=str,
                        default="/extra-volume-300gb/datasets/talk2car_trajectory/data",
                        help="Path to dataset root")
    parser.add_argument("--output", type=str, default="demo_trajectory.mp4",
                        help="Output video path")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of samples to visualize")
    parser.add_argument("--fps", type=int, default=1,
                        help="Video FPS (1 = 1 second per frame)")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Dataset split to use")
    parser.add_argument("--use_mlp_head", action="store_true",
                        help="Use MLP head instead of autoregressive GRU (default: GRU)")
    parser.add_argument("--gru_hidden_dim", type=int, default=256,
                        help="GRU hidden dimension")
    parser.add_argument("--num_gru_layers", type=int, default=2,
                        help="Number of GRU layers")

    args = parser.parse_args()

    create_demo_video(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        output_path=args.output,
        num_samples=args.num_samples,
        fps=args.fps,
        split=args.split,
        use_autoregressive=not args.use_mlp_head,
        gru_hidden_dim=args.gru_hidden_dim,
        num_gru_layers=args.num_gru_layers,
    )


if __name__ == "__main__":
    main()
