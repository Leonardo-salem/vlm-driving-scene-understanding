#!/usr/bin/env python3
"""
Video Demo for 7B Model - Full Sequence 0019
Uses checkpoint-400 on the longest test video (1059 frames)
"""
import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility')

import torch
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tasks.object_tracking.config import TrackingConfig
import json

# Color palette for track IDs (BGR for OpenCV)
COLORS = [
    (0, 0, 255),      # Red
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 255, 255),    # Yellow
    (255, 0, 255),    # Magenta
    (255, 255, 0),    # Cyan
    (128, 0, 255),    # Orange
    (255, 128, 0),    # Light Blue
]

def load_model(checkpoint_path, model_id="Qwen/Qwen2.5-VL-3B-Instruct"):
    """Load model from checkpoint"""
    print(f"Loading checkpoint from {checkpoint_path}...")
    print(f"Base model: {model_id}")

    processor = Qwen2_5_VLProcessor.from_pretrained(
        model_id, trust_remote_code=True
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()
    return model, processor

def load_sequence_frames(sequence_dir, max_frames=None):
    """Load all frames from sequence directory"""
    frames_dir = Path(sequence_dir)
    frame_files = sorted(frames_dir.glob("*.png"))

    if max_frames:
        frame_files = frame_files[:max_frames]

    print(f"Loading {len(frame_files)} frames from {sequence_dir}")

    frames = []
    for frame_file in tqdm(frame_files, desc="Loading frames"):
        img = Image.open(frame_file).convert("RGB")
        frames.append(img)

    return frames, [f.name for f in frame_files]

def run_inference_sliding_window(model, processor, frames, expression, window_size=8, stride=4):
    """
    Run inference on frames using sliding windows with expression
    Returns: dict of {frame_idx: tracks_list}
    """
    all_detections = {}  # frame_idx -> list of (track_id, bbox, is_target)

    # Create sliding windows
    windows = []
    for start_idx in range(0, len(frames) - window_size + 1, stride):
        end_idx = start_idx + window_size
        windows.append((start_idx, frames[start_idx:end_idx]))

    # Add final window if needed
    if len(frames) > window_size and (len(frames) - window_size) % stride != 0:
        windows.append((len(frames) - window_size, frames[-window_size:]))

    print(f"\nProcessing {len(windows)} windows (window_size={window_size}, stride={stride})...")

    for win_idx, (start_frame, window_frames) in enumerate(tqdm(windows, desc="Inference")):
        # Create prompt with expression matching Refer-KITTI-V2 style
        messages = [
            {
                "role": "system",
                "content": "You are an AI assistant for multi-object tracking in driving scenes. Track ALL objects across frames and mark which ones match the given description. Output all objects with their trajectories and is_target flags in JSON format."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Track all objects. Mark as target: {expression}"}
                ] + [{"type": "image"} for _ in window_frames]
            }
        ]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=window_frames, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=4096,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )

        generated_text = processor.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        # Parse JSON output
        try:
            start = generated_text.find('[')
            end = generated_text.rfind(']') + 1
            if start >= 0 and end > start:
                tracks_json = json.loads(generated_text[start:end])

                # Extract detections for each frame in this window
                for track in tracks_json:
                    track_id = track['track_id']
                    is_target = track.get('is_target', False)
                    trajectory = track['trajectory']

                    for frame_key, bbox in trajectory.items():
                        # Parse frame_0, frame_1, etc.
                        local_frame_idx = int(frame_key.split('_')[1])
                        global_frame_idx = start_frame + local_frame_idx

                        if global_frame_idx not in all_detections:
                            all_detections[global_frame_idx] = []

                        all_detections[global_frame_idx].append({
                            'track_id': track_id,
                            'bbox': bbox,
                            'is_target': is_target
                        })
        except Exception as e:
            print(f"  Warning: Failed to parse window {win_idx}: {e}")
            continue

    return all_detections

def draw_frame_with_detections(frame_pil, detections, frame_idx, total_frames, expression, model_name):
    """Draw bounding boxes on a frame with expression text"""
    img = np.array(frame_pil)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    height, width = img.shape[:2]

    # Draw expression text at top
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    expression_display = f"Target: {expression}"
    model_display = f"[{model_name}]"

    # Black background for header
    cv2.rectangle(img, (0, 0), (width, 60), (0, 0, 0), -1)
    cv2.putText(img, expression_display, (10, 25), font, font_scale, (255, 255, 255), font_thickness)
    cv2.putText(img, model_display, (10, 50), font, 0.5, (0, 255, 255), 1)

    if detections:
        for det in detections:
            track_id = det['track_id']
            bbox = det['bbox']
            is_target = det.get('is_target', False)

            x1, y1, x2, y2 = map(int, bbox)

            # Color and thickness - targets are highlighted
            color = COLORS[track_id % len(COLORS)]
            thickness = 3 if is_target else 2

            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

            # Label
            label = f"ID{track_id}"
            if is_target:
                label += " TARGET"

            font_scale_label = 0.5
            (lw, lh), baseline = cv2.getTextSize(label, font, font_scale_label, font_thickness)

            # Label background
            label_y = max(y1 - 5, lh + 65)
            cv2.rectangle(img, (x1, label_y - lh - 5), (x1 + lw + 5, label_y + 5), color, -1)
            cv2.putText(img, label, (x1 + 2, label_y), font, font_scale_label, (255, 255, 255), font_thickness)

    # Frame counter at bottom right
    frame_text = f"Frame {frame_idx + 1}/{total_frames}"
    cv2.rectangle(img, (width - 180, height - 35), (width, height), (0, 0, 0), -1)
    cv2.putText(img, frame_text, (width - 170, height - 12), font, 0.55, (255, 255, 255), 1)

    # Detection count at bottom left
    if detections:
        target_count = sum(1 for d in detections if d.get('is_target', False))
        det_text = f"{len(detections)} objects ({target_count} targets)"
    else:
        det_text = "0 objects"
    cv2.rectangle(img, (0, height - 35), (220, height), (0, 0, 0), -1)
    cv2.putText(img, det_text, (10, height - 12), font, 0.55, (255, 255, 255), 1)

    return img

def create_video(frames, detections, expression, output_path, model_name, fps=10):
    """Create MP4 video from frames with detections"""
    print(f"\nCreating video with {len(frames)} frames at {fps} fps...")

    # Get frame size from first frame
    first_frame = np.array(frames[0])
    height, width = first_frame.shape[:2]

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    for idx, frame in enumerate(tqdm(frames, desc="Rendering frames")):
        dets = detections.get(idx, [])
        img = draw_frame_with_detections(frame, dets, idx, len(frames), expression, model_name)
        out.write(img)

    out.release()

    # Re-encode with ffmpeg for better compatibility
    temp_path = str(output_path) + ".temp.mp4"
    import shutil
    shutil.move(str(output_path), temp_path)

    import subprocess
    cmd = f"ffmpeg -y -i {temp_path} -c:v libx264 -pix_fmt yuv420p -crf 23 {output_path}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode == 0:
        Path(temp_path).unlink()
        duration = len(frames) / fps
        print(f"\nVideo created: {output_path}")
        print(f"Duration: {duration:.1f} seconds ({len(frames)} frames @ {fps} fps)")
    else:
        shutil.move(temp_path, str(output_path))
        print(f"Note: Using basic mp4v codec (ffmpeg re-encoding failed)")

def main():
    print("="*80)
    print("7B MODEL DEMO - SEQUENCE 0019")
    print("="*80)

    # Configuration
    checkpoint_path = "/extra-volume-300gb/models/qwen25vl-7b-tracking-v2/checkpoint-700"
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    sequence_dir = "/data/refer-kitti-v2/KITTI/training/image_02/0019"
    output_path = Path("/home/ubuntu/vlm-autonomous-mobility/demo_7b_seq0019.mp4")
    expression = "automobiles that are black"  # Good expression with 506 annotated frames
    fps = 15  # Higher fps for smoother playback
    max_frames = 300  # Use 300 frames for practical demo

    print(f"\nConfiguration:")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Model: {model_id}")
    print(f"  Sequence: 0019 (using first {max_frames} frames)")
    print(f"  Expression: '{expression}'")
    print(f"  Output: {output_path}")

    # Load frames
    frames, frame_names = load_sequence_frames(sequence_dir, max_frames)
    print(f"Loaded {len(frames)} frames")

    # Load model
    model, processor = load_model(checkpoint_path, model_id)

    # Run inference with 8-frame windows, stride=6 for faster processing
    detections = run_inference_sliding_window(
        model, processor, frames, expression,
        window_size=8, stride=6
    )

    # Stats
    total_detections = sum(len(dets) for dets in detections.values())
    frames_with_dets = len([f for f in detections if len(detections[f]) > 0])
    target_detections = sum(
        sum(1 for d in dets if d.get('is_target', False))
        for dets in detections.values()
    )

    print(f"\n{'='*80}")
    print("DETECTION SUMMARY")
    print(f"{'='*80}")
    print(f"Total frames:           {len(frames)}")
    print(f"Frames with detections: {frames_with_dets}")
    print(f"Total detections:       {total_detections}")
    print(f"Target detections:      {target_detections}")
    print(f"Avg detections/frame:   {total_detections/len(frames):.1f}")
    print(f"{'='*80}\n")

    # Create video
    create_video(frames, detections, expression, output_path, "Qwen2.5-VL-7B checkpoint-700", fps=fps)

    print(f"\n{'='*80}")
    print("DEMO COMPLETE!")
    print(f"{'='*80}")
    print(f"Video saved to: {output_path}")
    print(f"\nPlay with: vlc {output_path}")

if __name__ == "__main__":
    main()
