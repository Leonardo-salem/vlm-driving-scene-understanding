"""
Demo using ORIGINAL Talk2Car-Trajectory visualization approach.

This script uses the visualization methods from the original repo to ensure
correct coordinate handling.
"""

import os
import sys
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from tqdm import tqdm
import torch

# Add the original repo to path for utils
sys.path.insert(0, '/home/ubuntu/vlm-autonomous-mobility/references/Talk2Car-Trajectory')
from utils.normalize_path import normalize_path_fixed_length

# Try to import optional dependencies
try:
    import scipy.interpolate as si
    HAS_SCIPY = True
except:
    HAS_SCIPY = False


def bspline(cv, n=100, degree=3, periodic=False):
    """B-spline interpolation from original repo."""
    cv = np.asarray(cv)
    count = len(cv)

    if periodic:
        factor, fraction = divmod(count+degree+1, count)
        cv = np.concatenate((cv,) * factor + (cv[:fraction],))
        count = len(cv)
        degree = np.clip(degree, 1, degree)
    else:
        degree = np.clip(degree, 1, count-1)

    kv = None
    if periodic:
        kv = np.arange(0-degree, count+degree+degree-1)
    else:
        kv = np.clip(np.arange(count+degree+1)-degree, 0, count-degree)

    u = np.linspace(periodic, (count-degree), n)
    return np.array(si.splev(u, (kv, cv.T, degree))).T


def draw_trajectory_on_topdown_original(
    img: Image.Image,
    trajectory_pixels: np.ndarray,  # (N, 2) in pixel coordinates
    color: tuple = (0, 255, 0),
    width: int = 3,
    label: str = None,
) -> Image.Image:
    """
    Draw trajectory on top-down image using PIXEL coordinates directly.

    This matches the original repo's approach - trajectories are in pixel coords.
    """
    img = img.copy()
    draw = ImageDraw.Draw(img)

    # Convert to list of tuples
    points = [(int(x), int(y)) for x, y in trajectory_pixels]

    # Draw trajectory line
    for i in range(len(points) - 1):
        draw.line([points[i], points[i+1]], fill=color, width=width)

    # Draw waypoints as circles
    for i, (px, py) in enumerate(points):
        r = 6 if i == 0 or i == len(points) - 1 else 3
        draw.ellipse([(px-r, py-r), (px+r, py+r)], fill=color)

    # Draw label at start
    if label:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except:
            font = ImageFont.load_default()

        if points:
            draw.text((points[0][0] + 10, points[0][1] - 25),
                     label, fill=color, font=font)

    return img


def draw_ego_vehicle(
    img: Image.Image,
    egobbox: np.ndarray,  # (4, 2) corners in pixels
    color: tuple = (255, 0, 0),
) -> Image.Image:
    """Draw ego vehicle bounding box."""
    img = img.copy()
    draw = ImageDraw.Draw(img)

    # Draw polygon
    points = [(int(x), int(y)) for x, y in egobbox]
    points.append(points[0])  # Close the polygon

    flat_points = []
    for p in points:
        flat_points.extend(p)

    draw.polygon(flat_points, fill=color, outline=color)

    return img


def create_visualization_original(
    frontal_img: Image.Image,
    topdown_img: Image.Image,
    gt_trajectory_pixels: np.ndarray,  # (N, 2) in BEV pixels
    egobbox: np.ndarray,  # (4, 2) corners
    command: str,
    sample_idx: int,
    frame_size: tuple = (1600, 900),
) -> np.ndarray:
    """Create visualization frame using original coordinate approach."""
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
    footer_h = 120

    # Header
    draw.text((margin, margin), f"Original Visualization - Sample {sample_idx}",
              fill=(255, 255, 255), font=title_font)

    # Layout: two images side by side
    img_area_h = frame_h - header_h - footer_h - margin * 2
    img_area_w = (frame_w - margin * 3) // 2

    # Resize frontal image
    frontal_resized = frontal_img.resize((img_area_w, img_area_h), Image.Resampling.LANCZOS)
    frame.paste(frontal_resized, (margin, header_h + margin))

    # Draw ego vehicle and trajectory on BEV
    topdown_with_viz = draw_ego_vehicle(topdown_img, egobbox, color=(255, 0, 0))
    topdown_with_viz = draw_trajectory_on_topdown_original(
        topdown_with_viz, gt_trajectory_pixels, color=(0, 255, 0), width=4, label="GT"
    )

    # Resize BEV image
    topdown_resized = topdown_with_viz.resize((img_area_w, img_area_h), Image.Resampling.LANCZOS)
    frame.paste(topdown_resized, (margin * 2 + img_area_w, header_h + margin))

    # Labels
    draw.text((margin, header_h + margin + img_area_h + 5), "Frontal View",
              fill=(180, 180, 180), font=text_font)
    draw.text((margin * 2 + img_area_w, header_h + margin + img_area_h + 5),
              "Bird's Eye View (Original Coords)",
              fill=(180, 180, 180), font=text_font)

    # Footer - Command
    footer_y = frame_h - footer_h
    cmd_display = f'Command: "{command[:120]}..."' if len(command) > 120 else f'Command: "{command}"'
    draw.text((margin, footer_y + 10), cmd_display, fill=(255, 255, 200), font=text_font)

    # Info
    draw.text((margin, footer_y + 40),
              "Using ORIGINAL pixel coordinates (no ego-centric conversion)",
              fill=(100, 200, 255), font=text_font)

    # Legend
    legend_x = frame_w - 200
    draw.rectangle([(legend_x, footer_y + 10), (legend_x + 25, footer_y + 25)], fill=(255, 0, 0))
    draw.text((legend_x + 35, footer_y + 8), "Ego Vehicle", fill=(180, 180, 180), font=text_font)
    draw.rectangle([(legend_x, footer_y + 35), (legend_x + 25, footer_y + 50)], fill=(0, 255, 0))
    draw.text((legend_x + 35, footer_y + 33), "GT Trajectory", fill=(180, 180, 180), font=text_font)

    return np.array(frame)


def load_sample_data(data_root: str, split: str, sample_idx: int):
    """Load a sample from the dataset."""
    # Load annotations
    anno_path = os.path.join(data_root, f"talk2car_trajectory_{split}.json")
    with open(anno_path, 'r') as f:
        raw_data = json.load(f)

    # Get sample by index
    items = list(raw_data.items())
    if sample_idx >= len(items):
        sample_idx = sample_idx % len(items)

    cmd_token, item = items[sample_idx]

    # Load images
    frontal_path = os.path.join(data_root, f"img_{item['image']}")
    topdown_path = os.path.join(data_root, "top_down", item['top-down'])

    frontal_img = Image.open(frontal_path).convert("RGB")
    topdown_img = Image.open(topdown_path).convert("RGB")

    # Get first trajectory (there may be multiple)
    trajectory_raw = item["trajectories"][0]

    # Interpolate to 20 points
    trajectory_fixed = normalize_path_fixed_length(trajectory_raw, 20)
    trajectory_pixels = np.array(trajectory_fixed)

    # Get ego bounding box
    egobbox = np.array(item["egobbox_top"])

    return {
        "frontal_img": frontal_img,
        "topdown_img": topdown_img,
        "trajectory_pixels": trajectory_pixels,
        "egobbox": egobbox,
        "command": item["command"],
        "cmd_token": cmd_token,
    }


def run_demo_original(
    data_root: str,
    output_path: str,
    num_samples: int = 20,
    split: str = "val",
):
    """Run demo with original visualization."""
    print(f"Creating demo with original visualization...")
    print(f"Output: {output_path}")

    # Load annotations to get total count
    anno_path = os.path.join(data_root, f"talk2car_trajectory_{split}.json")
    with open(anno_path, 'r') as f:
        raw_data = json.load(f)

    total_samples = len(raw_data)
    print(f"Total samples in {split}: {total_samples}")

    # Select random samples (same seed as our demo for comparison)
    np.random.seed(42)
    indices = np.random.choice(total_samples, min(num_samples, total_samples), replace=False)

    # Create video writer
    frame_size = (1600, 900)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, 1, frame_size)

    # Save frames directory
    frames_dir = os.path.join(os.path.dirname(output_path), "demo_frames_original")
    os.makedirs(frames_dir, exist_ok=True)

    for i, idx in enumerate(tqdm(indices, desc="Generating")):
        try:
            sample = load_sample_data(data_root, split, idx)

            frame = create_visualization_original(
                frontal_img=sample["frontal_img"],
                topdown_img=sample["topdown_img"],
                gt_trajectory_pixels=sample["trajectory_pixels"],
                egobbox=sample["egobbox"],
                command=sample["command"],
                sample_idx=idx,
                frame_size=frame_size,
            )

            # Save
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            video_writer.write(frame_bgr)
            cv2.imwrite(os.path.join(frames_dir, f"frame_{i:03d}.png"), frame_bgr)

            print(f"  Sample {idx}: {sample['command'][:50]}...")

        except Exception as e:
            print(f"  Error on sample {idx}: {e}")
            continue

    video_writer.release()

    print(f"\n{'='*50}")
    print(f"Demo saved to: {output_path}")
    print(f"Frames saved to: {frames_dir}")
    print(f"{'='*50}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str,
                        default="/extra-volume-300gb/datasets/talk2car_trajectory/data")
    parser.add_argument("--output", type=str, default="demo_original_visualization.mp4")
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--split", type=str, default="val")

    args = parser.parse_args()

    run_demo_original(
        data_root=args.data_root,
        output_path=args.output,
        num_samples=args.num_samples,
        split=args.split,
    )
