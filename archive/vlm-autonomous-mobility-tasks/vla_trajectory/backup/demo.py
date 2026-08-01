"""
Demo Script for Text-Based Trajectory VLA

Creates visualizations showing:
- Input images (frontal + BEV)
- Command text
- Generated trajectory vs Ground Truth
- Metrics
"""

import os
import sys
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from tqdm import tqdm
from transformers import AutoProcessor
from peft import PeftModel

from dataset import Talk2CarTrajectoryTextDataset, parse_trajectory_text
from model import Qwen25VL_TextTrajectory, compute_ade, compute_fde


def load_model(checkpoint_path: str, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", use_qlora: bool = True):
    """Load trained model from checkpoint."""
    from transformers import Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig

    print(f"Loading base model: {model_name}")

    if use_qlora:
        # Load with QLoRA (matching training setup)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    else:
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

    print(f"Loading LoRA weights from: {checkpoint_path}")
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()

    return model


def draw_trajectory_on_image(
    image: Image.Image,
    trajectory: np.ndarray,  # (N, 2) in meters, ego-centric
    color: tuple,
    width: int = 3,
    label: str = None,
    ego_position_pixels: tuple = (600, 700),  # Approximate ego position in BEV
    pixels_per_meter: float = 10.0,
) -> Image.Image:
    """Draw trajectory on BEV image."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    
    # Convert from ego-centric meters to pixel coordinates
    # Coordinate system:
    #   +X (ego-centric) = FORWARD = RIGHT in BEV image (increasing pixel X)
    #   +Y (ego-centric) = RIGHT turn = DOWN in BEV image (increasing pixel Y)
    #   -Y (ego-centric) = LEFT turn = UP in BEV image (decreasing pixel Y)
    points_pixels = []
    for x_m, y_m in trajectory:
        # x_m, y_m are relative to ego in meters
        # Convert to pixels and add ego position
        px = ego_position_pixels[0] + x_m * pixels_per_meter
        py = ego_position_pixels[1] + y_m * pixels_per_meter  # +Y = down (right), -Y = up (left)
        points_pixels.append((int(px), int(py)))
    
    # Draw trajectory line
    for i in range(len(points_pixels) - 1):
        draw.line([points_pixels[i], points_pixels[i+1]], fill=color, width=width)
    
    # Draw waypoints as circles
    for i, (px, py) in enumerate(points_pixels):
        r = 5 if i == 0 or i == len(points_pixels) - 1 else 2
        draw.ellipse([(px-r, py-r), (px+r, py+r)], fill=color)
    
    # Draw label
    if label:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        except:
            font = ImageFont.load_default()
        
        if points_pixels:
            draw.text((points_pixels[0][0] + 10, points_pixels[0][1] - 20), 
                     label, fill=color, font=font)
    
    return img


def create_visualization(
    frontal_img: Image.Image,
    topdown_img: Image.Image,
    pred_trajectory: np.ndarray,  # (N, 2) meters
    gt_trajectory: np.ndarray,    # (N, 2) meters
    command: str,
    ade: float,
    fde: float,
    generated_text: str,
    sample_idx: int,
    frame_size: tuple = (1600, 900),
    ego_center_pixels: tuple = (70, 400),  # Actual ego position from dataset
) -> np.ndarray:
    """Create a visualization frame."""
    frame_w, frame_h = frame_size
    
    # Create blank frame
    frame = Image.new('RGB', (frame_w, frame_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(frame)
    
    # Load fonts
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        text_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except:
        title_font = text_font = ImageFont.load_default()
    
    margin = 15
    header_h = 40
    footer_h = 150
    
    # Header
    draw.text((margin, margin), f"Text-Based Trajectory VLA - Sample {sample_idx}", 
              fill=(255, 255, 255), font=title_font)
    
    # Layout: two images side by side
    img_area_h = frame_h - header_h - footer_h - margin * 2
    img_area_w = (frame_w - margin * 3) // 2
    
    # Resize frontal image
    frontal_resized = frontal_img.resize((img_area_w, img_area_h), Image.Resampling.LANCZOS)
    frame.paste(frontal_resized, (margin, header_h + margin))
    
    # Draw trajectories on BEV
    topdown_with_traj = draw_trajectory_on_image(
        topdown_img, gt_trajectory, color=(0, 255, 0), width=4, label="GT",
        ego_position_pixels=ego_center_pixels
    )
    if pred_trajectory is not None:
        topdown_with_traj = draw_trajectory_on_image(
            topdown_with_traj, pred_trajectory, color=(0, 150, 255), width=4, label="Pred",
            ego_position_pixels=ego_center_pixels
        )
    
    # Resize BEV image
    topdown_resized = topdown_with_traj.resize((img_area_w, img_area_h), Image.Resampling.LANCZOS)
    frame.paste(topdown_resized, (margin * 2 + img_area_w, header_h + margin))
    
    # Labels
    draw.text((margin, header_h + margin + img_area_h + 5), "Frontal View", 
              fill=(180, 180, 180), font=text_font)
    draw.text((margin * 2 + img_area_w, header_h + margin + img_area_h + 5), "Bird's Eye View",
              fill=(180, 180, 180), font=text_font)
    
    # Footer
    footer_y = frame_h - footer_h
    
    # Command
    cmd_display = f'Command: "{command[:100]}..."' if len(command) > 100 else f'Command: "{command}"'
    draw.text((margin, footer_y + 10), cmd_display, fill=(255, 255, 200), font=text_font)
    
    # Generated text (truncated)
    gen_display = f"Generated: {generated_text[:80]}..." if len(generated_text) > 80 else f"Generated: {generated_text}"
    draw.text((margin, footer_y + 35), gen_display, fill=(150, 200, 255), font=text_font)
    
    # Metrics
    if pred_trajectory is not None:
        metrics_text = f"ADE: {ade:.2f}m  |  FDE: {fde:.2f}m"
        color = (100, 255, 100) if ade < 5.0 else (255, 150, 100)
    else:
        metrics_text = "Failed to parse trajectory!"
        color = (255, 100, 100)
    
    draw.text((margin, footer_y + 65), metrics_text, fill=color, font=title_font)
    
    # Legend
    legend_x = frame_w - 200
    draw.rectangle([(legend_x, footer_y + 10), (legend_x + 25, footer_y + 25)], fill=(0, 255, 0))
    draw.text((legend_x + 35, footer_y + 8), "Ground Truth", fill=(180, 180, 180), font=text_font)
    draw.rectangle([(legend_x, footer_y + 35), (legend_x + 25, footer_y + 50)], fill=(0, 150, 255))
    draw.text((legend_x + 35, footer_y + 33), "Prediction", fill=(180, 180, 180), font=text_font)
    
    # CNN Baseline reference
    draw.text((margin, footer_y + 100), "CNN Baseline: ADE=5.01m, FDE=8.46m", 
              fill=(120, 120, 120), font=text_font)
    
    return np.array(frame)


def run_demo(
    checkpoint_path: str,
    data_root: str,
    output_path: str,
    num_samples: int = 10,
    split: str = "val",
    use_qlora: bool = True,
):
    """Run demo visualization."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model (QLoRA handles device placement automatically)
    model = load_model(checkpoint_path, use_qlora=use_qlora)
    if not use_qlora:
        model = model.to(device)
    
    # Load processor
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True)
    
    # Load dataset (without processor for raw access)
    dataset = Talk2CarTrajectoryTextDataset(
        data_root=data_root,
        split=split,
        num_waypoints=20,
        processor=None,
        use_ego_centric=True,
    )
    
    print(f"Dataset: {len(dataset)} samples")
    print(f"Creating demo with {num_samples} samples...")
    
    # Select samples
    np.random.seed(42)
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    # Create video writer
    frame_size = (1600, 900)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, 1, frame_size)
    
    # Save frames directory
    frames_dir = Path(output_path).parent / "demo_frames"
    frames_dir.mkdir(exist_ok=True)
    
    total_ade = 0
    total_fde = 0
    successful_parses = 0
    
    for i, idx in enumerate(tqdm(indices, desc="Generating")):
        sample = dataset[idx]
        
        frontal_img = sample["frontal_image"]
        topdown_img = sample["topdown_image"]
        command = sample["command"]
        gt_array = sample["trajectory_array"].numpy()  # Normalized [-1, 1]
        gt_text = sample["trajectory_text"]
        ego_center_pixels = sample["ego_center_pixels"]  # Actual ego position
        
        # Prepare input for generation
        system_msg = "You are an autonomous driving trajectory predictor."
        user_content = [
            {"type": "image", "image": frontal_img},
            {"type": "image", "image": topdown_img},
            {"type": "text", "text": (
                f"Frontal view and bird's-eye view of a driving scene.\n"
                f"Command: \"{command}\"\n"
                f"Predict the trajectory as 20 waypoints (x,y coordinates relative to ego vehicle):"
            )}
        ]
        
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[frontal_img, topdown_img], return_tensors="pt")
        
        # Move to device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        pixel_values = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
        image_grid_thw = inputs.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                max_new_tokens=200,
                do_sample=False,
            )
        
        # Decode
        prompt_len = input_ids.shape[1]
        generated_ids = outputs[0, prompt_len:]
        generated_text = processor.decode(generated_ids, skip_special_tokens=True)
        
        # Parse trajectory
        pred_meters = parse_trajectory_text(generated_text, num_waypoints=20, normalize_range=100.0)
        gt_meters = gt_array * 100.0  # Convert to meters
        
        # Compute metrics
        if pred_meters is not None:
            ade = compute_ade(pred_meters, gt_meters)
            fde = compute_fde(pred_meters, gt_meters)
            successful_parses += 1
        else:
            ade = float('inf')
            fde = float('inf')
            pred_meters = None
        
        total_ade += ade if ade != float('inf') else 0
        total_fde += fde if fde != float('inf') else 0
        
        # Create visualization
        frame = create_visualization(
            frontal_img=frontal_img,
            topdown_img=topdown_img,
            pred_trajectory=pred_meters,
            gt_trajectory=gt_meters,
            command=command,
            ade=ade,
            fde=fde,
            generated_text=generated_text,
            sample_idx=idx,
            frame_size=frame_size,
            ego_center_pixels=tuple(ego_center_pixels),
        )
        
        # Save
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)
        cv2.imwrite(str(frames_dir / f"frame_{i:03d}.png"), frame_bgr)
        
        print(f"  Sample {idx}: ADE={ade:.2f}m, FDE={fde:.2f}m")
    
    video_writer.release()
    
    # Summary
    avg_ade = total_ade / max(1, successful_parses)
    avg_fde = total_fde / max(1, successful_parses)
    
    print(f"\n{'='*50}")
    print(f"Demo saved to: {output_path}")
    print(f"Frames saved to: {frames_dir}")
    print(f"\nResults over {num_samples} samples:")
    print(f"  Parse success rate: {successful_parses}/{num_samples} ({100*successful_parses/num_samples:.1f}%)")
    print(f"  Average ADE: {avg_ade:.2f}m")
    print(f"  Average FDE: {avg_fde:.2f}m")
    print(f"\nCNN Baseline: ADE=5.01m, FDE=8.46m")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, 
                        default="/extra-volume-300gb/datasets/talk2car_trajectory/data")
    parser.add_argument("--output", type=str, default="demo_text_trajectory.mp4")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--split", type=str, default="val")
    
    args = parser.parse_args()
    
    run_demo(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        output_path=args.output,
        num_samples=args.num_samples,
        split=args.split,
    )


if __name__ == "__main__":
    main()
