"""
Fixed Refer-KITTI dataset for MULTI-OBJECT tracking
Key fix: Include ALL objects in the scene, not just targets
"""

import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, List, Dict
import random

class ReferKITTITrackingDatasetFixed(Dataset):
    """
    Fixed Refer-KITTI dataset that includes ALL objects for proper multi-object tracking.

    Key improvements:
    1. Includes ALL objects in the scene (not just targets)
    2. Marks which objects are targets with is_target flag
    3. Trains model to distinguish between target and non-target objects
    """

    def __init__(
        self,
        config,
        split: str = 'train',
        processor: Optional = None,
        include_all_objects: bool = True  # NEW: Control whether to include all objects
    ):
        self.config = config
        self.split = split
        self.processor = processor
        self.num_frames = config.num_frames
        self.include_all_objects = include_all_objects  # Key flag for multi-object

        self.data_root = Path(config.refer_kitti_root)
        self.kitti_images_root = Path(config.kitti_images_root)

        # Get all expression files
        self.samples = []
        self._load_samples()

        print(f"Found {len(self.samples)} {split} samples")
        print(f"Multi-object mode: {'ENABLED' if include_all_objects else 'DISABLED (legacy single-object)'}")

        if len(self.samples) == 0:
            raise ValueError(f"No samples found! Check paths:\n  data_root: {self.data_root}\n  kitti_images_root: {self.kitti_images_root}")

    def _load_samples(self):
        """Load all samples for the split"""
        expression_root = self.data_root / 'expression'

        # List all video directories
        video_dirs = sorted([d for d in expression_root.iterdir() if d.is_dir()])

        # Official TempRMOT split for Refer-KITTI-V2
        # Test: videos 0005, 0011, 0013, 0019 (4 videos, 862 annotations)
        # Train: all other videos (17 videos, 8916 annotations)
        # No validation set - matching TempRMOT protocol
        TEST_VIDEOS = {'0005', '0011', '0013', '0019'}

        if self.split == 'train':
            video_dirs = [v for v in video_dirs if v.name not in TEST_VIDEOS]
        elif self.split == 'val':
            # No validation set in official TempRMOT - use test set for compatibility
            print("WARNING: No validation set in official TempRMOT split. Using test set.")
            video_dirs = [v for v in video_dirs if v.name in TEST_VIDEOS]
        else:  # test
            video_dirs = [v for v in video_dirs if v.name in TEST_VIDEOS]

        # Collect all expression files
        for video_dir in video_dirs:
            video_id = video_dir.name

            # Check for images in the KITTI images root
            image_dir = self.kitti_images_root / 'training' / 'image_02' / video_id

            if not image_dir.exists():
                print(f"Warning: No images found for video {video_id} at {image_dir}")
                continue

            # Get all expression JSON files for this video
            for json_file in video_dir.glob('*.json'):
                self.samples.append({
                    'video_id': video_id,
                    'expression_file': json_file,
                    'image_dir': image_dir
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_info = self.samples[idx]
        video_id = sample_info['video_id']
        image_dir = sample_info['image_dir']

        # Load expression
        with open(sample_info['expression_file'], 'r') as f:
            expr_data = json.load(f)

        sentence = expr_data['sentence']
        frame_labels = expr_data['label']

        # Get frames that have annotations
        annotated_frames = sorted([int(f) for f in frame_labels.keys()])

        if len(annotated_frames) == 0:
            # Skip this sample if no annotations
            return self.__getitem__((idx + 1) % len(self))

        # Sample consecutive frames
        if len(annotated_frames) >= self.num_frames:
            start_idx = np.random.randint(0, max(1, len(annotated_frames) - self.num_frames + 1))
            selected_frames = annotated_frames[start_idx:start_idx + self.num_frames]
        else:
            selected_frames = annotated_frames
            while len(selected_frames) < self.num_frames:
                selected_frames.append(selected_frames[-1])

        # Load images and annotations
        frames_data = []

        for frame_id in selected_frames:
            # Load image
            img_path = image_dir / f'{frame_id:06d}.png'
            if not img_path.exists():
                print(f"Warning: Image not found: {img_path}")
                return self.__getitem__((idx + 1) % len(self))

            image = Image.open(img_path).convert('RGB')

            # Load bounding boxes
            label_path = self.data_root / 'labels_with_ids' / 'image_02' / video_id / f'{frame_id:06d}.txt'

            if label_path.exists():
                labels = np.loadtxt(label_path, dtype=np.float32).reshape(-1, 6)
                w, h = image.size

                # Get referred track IDs for this frame
                ref_track_ids = [int(tid) for tid in frame_labels.get(str(frame_id), [])]

                # Process each box
                boxes_with_ids = []
                for label in labels:
                    track_id = int(label[1])
                    # Convert to pixel coordinates
                    x1 = float(label[2] * w)
                    y1 = float(label[3] * h)
                    x2 = float(x1 + label[4] * w)
                    y2 = float(y1 + label[5] * h)

                    is_target = track_id in ref_track_ids

                    # CRITICAL FIX: Include ALL objects, not just targets
                    if self.include_all_objects:
                        # Include ALL objects with target flag
                        boxes_with_ids.append({
                            'track_id': track_id,
                            'bbox': [x1, y1, x2, y2],
                            'is_target': is_target
                        })
                    else:
                        # Legacy mode: only targets (this was the bug)
                        if is_target:
                            boxes_with_ids.append({
                                'track_id': track_id,
                                'bbox': [x1, y1, x2, y2],
                                'is_target': is_target
                            })
            else:
                print(f"Warning: No labels found for {label_path}")
                boxes_with_ids = []

            frames_data.append({
                'image': image,
                'frame_id': frame_id,
                'boxes': boxes_with_ids
            })

        # Log statistics for debugging
        total_objects = sum(len(f['boxes']) for f in frames_data)
        target_objects = sum(sum(1 for b in f['boxes'] if b['is_target']) for f in frames_data)
        if self.include_all_objects and total_objects > 0:
            print(f"Sample {idx}: {total_objects} total objects, {target_objects} targets")

        # Format for Qwen2.5-VL
        images = [f['image'] for f in frames_data]

        # Format tracking ground truth
        gt_tracks = self._format_tracks_for_training(frames_data)

        # Create messages - Assistant should generate all objects with target flags
        system_prompt = (
            "You are an AI assistant for multi-object tracking in driving scenes. "
            "Track ALL objects across frames and mark which ones match the given description. "
            "Output all objects with their trajectories and is_target flags in JSON format."
        )

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Track all objects. Mark as target: {sentence}"},
                ] + [{"type": "image"} for _ in images]
            },
            {
                "role": "assistant",
                "content": json.dumps(gt_tracks, separators=(',', ':'))  # Plain string!
            }
        ]

        return {
            'images': images,
            'messages': messages,
            'gt_tracks': gt_tracks,
            'video_id': video_id,
            'expression': sentence,
            'total_objects': total_objects,
            'target_objects': target_objects
        }

    def _format_tracks_for_training(self, frames_data):
        """
        Format tracking annotations for training.
        CRITICAL: Include ALL objects with is_target flags.
        """
        tracks = {}

        for frame_idx, frame_data in enumerate(frames_data):
            for box_info in frame_data['boxes']:
                track_id = box_info['track_id']
                if track_id not in tracks:
                    tracks[track_id] = {
                        "track_id": track_id,
                        "is_target": box_info['is_target'],  # Critical flag
                        "trajectory": {}
                    }
                tracks[track_id]["trajectory"][f'frame_{frame_idx}'] = box_info['bbox']

        # Convert to list format - includes ALL objects
        track_list = list(tracks.values())

        # Sort by track_id for consistency
        track_list.sort(key=lambda x: x['track_id'])

        return track_list


def test_fixed_dataset():
    """Test the fixed dataset to ensure it loads all objects"""
    from tasks.object_tracking.config import TrackingConfig
    from transformers import AutoProcessor

    config = TrackingConfig.from_yaml()
    processor = AutoProcessor.from_pretrained(config.model_id, trust_remote_code=True)

    # Test both modes
    for include_all in [False, True]:
        print(f"\n{'='*60}")
        print(f"Testing with include_all_objects={include_all}")
        print('='*60)

        dataset = ReferKITTITrackingDatasetFixed(
            config=config,
            split='train',
            processor=processor,
            include_all_objects=include_all
        )

        if len(dataset) > 0:
            sample = dataset[0]
            print(f"Expression: {sample['expression']}")
            print(f"Total objects: {sample.get('total_objects', 0)}")
            print(f"Target objects: {sample.get('target_objects', 0)}")
            print(f"GT tracks: {len(sample['gt_tracks'])} tracks")

            # Show track details
            for track in sample['gt_tracks'][:3]:  # Show first 3
                print(f"  Track {track['track_id']}: is_target={track['is_target']}, "
                      f"frames={len(track['trajectory'])}")


if __name__ == "__main__":
    test_fixed_dataset()