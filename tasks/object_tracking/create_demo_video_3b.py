#!/usr/bin/env python3
"""
Create demo video for Qwen2.5-VL-3B object tracking.

This script generates a video showing the model's tracking predictions
overlaid on the original frames, with track IDs and bounding boxes.

Usage:
    python create_demo_video_3b.py --checkpoint /path/to/checkpoint --num_frames 8 --sample_idx 0
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
import random
import numpy as np
import torch
import cv2
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
from peft import PeftModel

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset_3b import ReferKITTIDataset3B
from tasks.object_tracking.utils_3b import extract_tracks_from_output


# Colors for different track IDs (BGR format for OpenCV)
COLORS = [
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 0, 255),    # Orange
    (255, 128, 0),    # Light blue
    (0, 128, 255),    # Orange-red
    (128, 255, 0),    # Lime
    (255, 0, 128),    # Pink
    (0, 255, 128),    # Spring green
    (128, 128, 255),  # Light coral
    (255, 128, 128),  # Light blue
    (128, 255, 128),  # Light green
    (255, 255, 128),  # Light cyan
]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_3b_checkpoint(checkpoint_path: str):
    """Load 3B model from checkpoint"""
    print(f"Loading 3B checkpoint from {checkpoint_path}")
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

    processor = Qwen2_5_VLProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()

    return model, processor


def draw_bbox(image, bbox, track_id, is_target, color, thickness=2):
    """Draw bounding box with track ID label"""
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Draw rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    # Prepare label
    label = f"ID:{track_id}"
    if is_target:
        label += " [TARGET]"

    # Draw label background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

    cv2.rectangle(image, (x1, y1 - text_height - 10), (x1 + text_width + 4, y1), color, -1)
    cv2.putText(image, label, (x1 + 2, y1 - 5), font, font_scale, (255, 255, 255), font_thickness)

    return image


def draw_gt_bbox(image, bbox, track_id, is_target, thickness=2):
    """Draw ground truth bounding box (dashed, different style)"""
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Use white color for GT
    color = (255, 255, 255)

    # Draw dashed rectangle
    dash_length = 10
    gap_length = 5

    # Top edge
    for i in range(x1, x2, dash_length + gap_length):
        cv2.line(image, (i, y1), (min(i + dash_length, x2), y1), color, thickness)
    # Bottom edge
    for i in range(x1, x2, dash_length + gap_length):
        cv2.line(image, (i, y2), (min(i + dash_length, x2), y2), color, thickness)
    # Left edge
    for i in range(y1, y2, dash_length + gap_length):
        cv2.line(image, (x1, i), (x1, min(i + dash_length, y2)), color, thickness)
    # Right edge
    for i in range(y1, y2, dash_length + gap_length):
        cv2.line(image, (x2, i), (x2, min(i + dash_length, y2)), color, thickness)

    # Draw small GT label
    label = f"GT:{track_id}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, label, (x1 + 2, y2 + 15), font, 0.4, color, 1)

    return image


def create_info_panel(width, height, expression, frame_idx, num_frames,
                      num_pred_tracks, num_gt_tracks, model_name):
    """Create an info panel to display alongside the video"""
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:] = (40, 40, 40)  # Dark gray background

    font = cv2.FONT_HERSHEY_SIMPLEX
    y_offset = 30
    line_height = 25

    # Title
    cv2.putText(panel, "VLM Object Tracking Demo", (10, y_offset), font, 0.7, (255, 255, 255), 2)
    y_offset += line_height + 10

    # Model name
    cv2.putText(panel, f"Model: {model_name}", (10, y_offset), font, 0.5, (200, 200, 200), 1)
    y_offset += line_height

    # Frame info
    cv2.putText(panel, f"Frame: {frame_idx + 1}/{num_frames}", (10, y_offset), font, 0.5, (200, 200, 200), 1)
    y_offset += line_height + 10

    # Expression (query)
    cv2.putText(panel, "Query:", (10, y_offset), font, 0.5, (100, 255, 100), 1)
    y_offset += line_height

    # Word wrap for expression
    words = expression.split()
    line = ""
    for word in words:
        test_line = line + " " + word if line else word
        (text_width, _), _ = cv2.getTextSize(test_line, font, 0.5, 1)
        if text_width < width - 20:
            line = test_line
        else:
            cv2.putText(panel, line, (10, y_offset), font, 0.5, (255, 255, 100), 1)
            y_offset += line_height
            line = word
    if line:
        cv2.putText(panel, line, (10, y_offset), font, 0.5, (255, 255, 100), 1)
        y_offset += line_height + 10

    # Statistics
    cv2.putText(panel, "Statistics:", (10, y_offset), font, 0.5, (100, 255, 100), 1)
    y_offset += line_height
    cv2.putText(panel, f"  Predicted tracks: {num_pred_tracks}", (10, y_offset), font, 0.5, (200, 200, 200), 1)
    y_offset += line_height
    cv2.putText(panel, f"  Ground truth tracks: {num_gt_tracks}", (10, y_offset), font, 0.5, (200, 200, 200), 1)
    y_offset += line_height + 10

    # Legend
    cv2.putText(panel, "Legend:", (10, y_offset), font, 0.5, (100, 255, 100), 1)
    y_offset += line_height
    cv2.rectangle(panel, (10, y_offset - 10), (30, y_offset + 5), (0, 255, 0), -1)
    cv2.putText(panel, "Predicted (solid)", (40, y_offset), font, 0.4, (200, 200, 200), 1)
    y_offset += line_height
    cv2.rectangle(panel, (10, y_offset - 10), (30, y_offset + 5), (255, 255, 255), 1)
    cv2.putText(panel, "Ground truth (dashed)", (40, y_offset), font, 0.4, (200, 200, 200), 1)

    return panel


def generate_demo_video(
    model,
    processor,
    dataset,
    sample_idx: int,
    output_path: str,
    show_gt: bool = True,
    fps: int = 2
):
    """Generate a demo video for a single sample"""

    sample = dataset[sample_idx]
    expression = sample['expression']
    images = sample['images']
    gt_tracks = sample.get('gt_tracks', [])
    num_frames = len(images)

    print(f"\nGenerating demo for sample {sample_idx}")
    print(f"Expression: {expression}")
    print(f"Number of frames: {num_frames}")
    print(f"GT tracks: {len(gt_tracks)}")

    # Run inference
    print("Running model inference...")
    messages = sample['messages'][:-1]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=processor.tokenizer.eos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )

    generated_text = processor.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    pred_tracks = extract_tracks_from_output(generated_text)

    print(f"Predicted tracks: {len(pred_tracks)}")

    # Convert predictions to frame-indexed format
    pred_by_frame = {}
    for track_id, frames in pred_tracks.items():
        for frame_info in frames:
            frame_idx = frame_info['frame']
            if frame_idx not in pred_by_frame:
                pred_by_frame[frame_idx] = []
            pred_by_frame[frame_idx].append({
                'track_id': track_id,
                'bbox': frame_info['bbox'],
                'is_target': frame_info.get('is_target', False)
            })

    # Convert GT to frame-indexed format
    gt_by_frame = {}
    for gt_track in gt_tracks:
        track_id = gt_track.get('track_id', 0)
        is_target = gt_track.get('is_target', False)
        trajectory = gt_track.get('trajectory', {})

        for frame_key, bbox in trajectory.items():
            frame_idx = int(frame_key.split('_')[1])
            if frame_idx not in gt_by_frame:
                gt_by_frame[frame_idx] = []
            gt_by_frame[frame_idx].append({
                'track_id': track_id,
                'bbox': bbox,
                'is_target': is_target
            })

    # Create video frames
    print("Creating video frames...")
    video_frames = []

    # Get frame dimensions
    first_img = images[0]
    if isinstance(first_img, Image.Image):
        img_width, img_height = first_img.size
    else:
        img_height, img_width = first_img.shape[:2]

    # Info panel width
    panel_width = 300

    for frame_idx in range(num_frames):
        # Convert PIL image to OpenCV format
        img = images[frame_idx]
        if isinstance(img, Image.Image):
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        else:
            frame = img.copy()

        # Draw GT bboxes (if enabled)
        if show_gt and frame_idx in gt_by_frame:
            for det in gt_by_frame[frame_idx]:
                # Only show target GT objects
                if det['is_target']:
                    frame = draw_gt_bbox(
                        frame,
                        det['bbox'],
                        det['track_id'],
                        det['is_target']
                    )

        # Draw predicted bboxes
        if frame_idx in pred_by_frame:
            for det in pred_by_frame[frame_idx]:
                color = COLORS[det['track_id'] % len(COLORS)]
                frame = draw_bbox(
                    frame,
                    det['bbox'],
                    det['track_id'],
                    det['is_target'],
                    color
                )

        # Add frame number
        cv2.putText(frame, f"Frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Create info panel
        panel = create_info_panel(
            panel_width, img_height, expression, frame_idx, num_frames,
            len(pred_tracks), len([t for t in gt_tracks if t.get('is_target', False)]),
            "Qwen2.5-VL-3B"
        )

        # Combine frame and panel
        combined = np.hstack([frame, panel])
        video_frames.append(combined)

    # Write video
    print(f"Writing video to {output_path}...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_height, out_width = video_frames[0].shape[:2]
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))

    for frame in video_frames:
        out.write(frame)

    out.release()
    print(f"Video saved to: {output_path}")

    # Also save individual frames
    frames_dir = output_path.replace('.mp4', '_frames')
    os.makedirs(frames_dir, exist_ok=True)
    for i, frame in enumerate(video_frames):
        cv2.imwrite(os.path.join(frames_dir, f'frame_{i:04d}.png'), frame)
    print(f"Frames saved to: {frames_dir}/")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Create demo video for 3B tracking")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--num_frames", type=int, default=8, help="Number of frames")
    parser.add_argument("--sample_idx", type=int, default=0, help="Sample index to visualize")
    parser.add_argument("--num_samples", type=int, default=3, help="Number of samples to generate")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--fps", type=int, default=2, help="Video FPS")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_gt", action="store_true", help="Don't show ground truth")
    args = parser.parse_args()

    set_seed(args.seed)

    # Set output directory
    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(args.checkpoint), 'demo_videos')
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("3B MODEL VIDEO DEMO GENERATOR")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Frames: {args.num_frames}")
    print(f"Output dir: {args.output_dir}")
    print("=" * 60)

    # Load config and model
    config = TrackingConfig.from_yaml()
    model, processor = load_3b_checkpoint(args.checkpoint)

    # Load dataset
    print(f"\nLoading dataset with {args.num_frames} frames...")
    dataset = ReferKITTIDataset3B(
        config=config,
        split='val',
        processor=processor,
        include_all_objects=True,
        num_frames_override=args.num_frames
    )
    print(f"Dataset size: {len(dataset)}")

    # Generate videos for multiple samples
    for i in range(args.num_samples):
        sample_idx = args.sample_idx + i
        if sample_idx >= len(dataset):
            print(f"Sample {sample_idx} out of range, stopping.")
            break

        output_path = os.path.join(
            args.output_dir,
            f'tracking_demo_sample{sample_idx}_{args.num_frames}frames.mp4'
        )

        generate_demo_video(
            model=model,
            processor=processor,
            dataset=dataset,
            sample_idx=sample_idx,
            output_path=output_path,
            show_gt=not args.no_gt,
            fps=args.fps
        )

    print("\n" + "=" * 60)
    print("Demo generation complete!")
    print(f"Videos saved to: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
