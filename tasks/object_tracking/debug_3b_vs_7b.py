#!/usr/bin/env python3
"""
Debug script to compare 3B vs 7B model outputs directly.
Helps identify why 3B has much lower DetA.
"""
import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility')

import torch
import json
import numpy as np
import random
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tasks.object_tracking.dataset_fixed import ReferKITTITrackingDatasetFixed
from tasks.object_tracking.dataset_3b import ReferKITTIDataset3B
from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.utils import extract_tracks_from_output

# Set seeds
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

def load_model(model_id, checkpoint_path):
    """Load model from checkpoint"""
    processor = Qwen2_5_VLProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()
    return model, processor


def generate_output(model, processor, sample):
    """Generate output for a sample"""
    messages = sample['messages'][:-1]  # Remove assistant response
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=sample['images'], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=processor.tokenizer.eos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id
        )

    generated_text = processor.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated_text


def analyze_output(output_text, model_name):
    """Analyze the generated output"""
    print(f"\n{'='*60}")
    print(f"{model_name} OUTPUT ANALYSIS")
    print(f"{'='*60}")

    # Parse JSON
    try:
        start = output_text.find('[{')
        end = output_text.rfind('}]') + 2

        if start >= 0 and end > start:
            json_str = output_text[start:end]
            tracks = json.loads(json_str)

            print(f"Total tracks: {len(tracks)}")

            # Count targets
            targets = sum(1 for t in tracks if t.get('is_target', False))
            non_targets = len(tracks) - targets
            print(f"Target tracks: {targets}")
            print(f"Non-target tracks: {non_targets}")

            # Check bounding box format
            print(f"\nSample bounding boxes:")
            for i, track in enumerate(tracks[:3]):
                track_id = track.get('track_id')
                is_target = track.get('is_target')
                traj = track.get('trajectory', {})

                print(f"  Track {track_id} (target={is_target}):")
                for frame_key, bbox in list(traj.items())[:2]:
                    print(f"    {frame_key}: {bbox}")

            # Calculate total detections (frames across all tracks)
            total_detections = sum(len(t.get('trajectory', {})) for t in tracks)
            print(f"\nTotal detections (frames): {total_detections}")

            # Check bbox value ranges
            all_bboxes = []
            for track in tracks:
                for bbox in track.get('trajectory', {}).values():
                    if isinstance(bbox, list) and len(bbox) == 4:
                        all_bboxes.append(bbox)

            if all_bboxes:
                bboxes_arr = np.array(all_bboxes)
                print(f"\nBounding box statistics:")
                print(f"  x1: min={bboxes_arr[:,0].min():.1f}, max={bboxes_arr[:,0].max():.1f}")
                print(f"  y1: min={bboxes_arr[:,1].min():.1f}, max={bboxes_arr[:,1].max():.1f}")
                print(f"  x2: min={bboxes_arr[:,2].min():.1f}, max={bboxes_arr[:,2].max():.1f}")
                print(f"  y2: min={bboxes_arr[:,3].min():.1f}, max={bboxes_arr[:,3].max():.1f}")

            return tracks
        else:
            print("ERROR: No valid JSON found")
            print(f"Raw output (first 500 chars): {output_text[:500]}")
            return []

    except Exception as e:
        print(f"ERROR parsing output: {e}")
        print(f"Raw output (first 500 chars): {output_text[:500]}")
        return []


def analyze_ground_truth(gt_tracks, sample):
    """Analyze ground truth"""
    print(f"\n{'='*60}")
    print("GROUND TRUTH ANALYSIS")
    print(f"{'='*60}")

    print(f"Total GT tracks: {len(gt_tracks)}")

    targets = sum(1 for t in gt_tracks if t.get('is_target', False))
    print(f"Target tracks: {targets}")
    print(f"Non-target tracks: {len(gt_tracks) - targets}")

    # Total detections
    total_detections = sum(len(t.get('trajectory', {})) for t in gt_tracks)
    print(f"Total detections (frames): {total_detections}")

    # Sample bboxes
    print(f"\nSample GT bounding boxes:")
    for i, track in enumerate(gt_tracks[:3]):
        track_id = track.get('track_id')
        is_target = track.get('is_target')
        traj = track.get('trajectory', {})

        print(f"  Track {track_id} (target={is_target}):")
        for frame_key, bbox in list(traj.items())[:2]:
            print(f"    {frame_key}: {[f'{v:.1f}' for v in bbox]}")

    # Check bbox value ranges
    all_bboxes = []
    for track in gt_tracks:
        for bbox in track.get('trajectory', {}).values():
            if isinstance(bbox, list) and len(bbox) == 4:
                all_bboxes.append(bbox)

    if all_bboxes:
        bboxes_arr = np.array(all_bboxes)
        print(f"\nGT Bounding box statistics:")
        print(f"  x1: min={bboxes_arr[:,0].min():.1f}, max={bboxes_arr[:,0].max():.1f}")
        print(f"  y1: min={bboxes_arr[:,1].min():.1f}, max={bboxes_arr[:,1].max():.1f}")
        print(f"  x2: min={bboxes_arr[:,2].min():.1f}, max={bboxes_arr[:,2].max():.1f}")
        print(f"  y2: min={bboxes_arr[:,3].min():.1f}, max={bboxes_arr[:,3].max():.1f}")

    return gt_tracks


def main():
    config = TrackingConfig.from_yaml()

    # Paths
    model_3b_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    model_7b_id = "Qwen/Qwen2.5-VL-7B-Instruct"

    checkpoint_3b = "/extra-volume-300gb/models/qwen25vl-3b-tracking/checkpoint-400"
    checkpoint_7b = "/data/checkpoints/qwen25vl-rmot-multiobject/checkpoint-200"

    print(f"{'='*80}")
    print("DEBUG: COMPARING 3B vs 7B MODEL OUTPUTS")
    print(f"{'='*80}")
    print(f"3B checkpoint: {checkpoint_3b}")
    print(f"7B checkpoint: {checkpoint_7b}")

    # Load datasets
    print("\nLoading 3B dataset (8 frames)...")
    processor_3b = Qwen2_5_VLProcessor.from_pretrained(model_3b_id, trust_remote_code=True)
    dataset_3b = ReferKITTIDataset3B(
        config=config, split='val', processor=processor_3b,
        include_all_objects=True, num_frames_override=8
    )

    print("Loading 7B dataset (3 frames - as trained)...")
    processor_7b = Qwen2_5_VLProcessor.from_pretrained(model_7b_id, trust_remote_code=True)
    dataset_7b = ReferKITTITrackingDatasetFixed(
        config=config, split='val', processor=processor_7b, include_all_objects=True
    )

    # Load models
    print("\nLoading 3B model...")
    model_3b, processor_3b = load_model(model_3b_id, checkpoint_3b)

    print("Loading 7B model...")
    model_7b, processor_7b = load_model(model_7b_id, checkpoint_7b)

    # Compare on first few samples
    print(f"\n{'#'*80}")
    print("COMPARING OUTPUTS ON SAMPLE 0")
    print(f"{'#'*80}")

    sample_3b = dataset_3b[0]
    sample_7b = dataset_7b[0]

    print(f"\n3B Sample - Expression: {sample_3b['expression']}")
    print(f"3B Sample - Num frames: {len(sample_3b['images'])}")
    print(f"7B Sample - Expression: {sample_7b['expression']}")
    print(f"7B Sample - Num frames: {len(sample_7b['images'])}")

    # Generate outputs
    print("\nGenerating 3B output...")
    output_3b = generate_output(model_3b, processor_3b, sample_3b)

    print("Generating 7B output...")
    output_7b = generate_output(model_7b, processor_7b, sample_7b)

    # Analyze outputs
    tracks_3b = analyze_output(output_3b, "3B MODEL")
    tracks_7b = analyze_output(output_7b, "7B MODEL")

    # Analyze ground truth
    gt_3b = analyze_ground_truth(sample_3b['gt_tracks'], sample_3b)

    # Summary comparison
    print(f"\n{'='*80}")
    print("SUMMARY COMPARISON")
    print(f"{'='*80}")

    print(f"\n{'Metric':<30} {'3B (8 frames)':<20} {'7B (3 frames)':<20}")
    print("-" * 70)
    print(f"{'Generated tracks':<30} {len(tracks_3b):<20} {len(tracks_7b):<20}")
    print(f"{'GT tracks':<30} {len(gt_3b):<20} {len(sample_7b['gt_tracks']):<20}")

    if tracks_3b:
        targets_3b = sum(1 for t in tracks_3b if t.get('is_target', False))
        detections_3b = sum(len(t.get('trajectory', {})) for t in tracks_3b)
    else:
        targets_3b = 0
        detections_3b = 0

    if tracks_7b:
        targets_7b = sum(1 for t in tracks_7b if t.get('is_target', False))
        detections_7b = sum(len(t.get('trajectory', {})) for t in tracks_7b)
    else:
        targets_7b = 0
        detections_7b = 0

    print(f"{'Generated target tracks':<30} {targets_3b:<20} {targets_7b:<20}")
    print(f"{'Generated detections':<30} {detections_3b:<20} {detections_7b:<20}")

    print(f"\n{'='*80}")


if __name__ == "__main__":
    main()
