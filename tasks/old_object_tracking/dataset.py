
import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, List, Dict
import random

class ReferKITTITrackingDataset(Dataset):
    """Refer-KITTI dataset for object tracking"""
    
    def __init__(
        self, 
        config,
        split: str = 'train',
        processor: Optional = None
    ):
        self.config = config
        self.split = split
        self.processor = processor
        self.num_frames = config.num_frames
        
        self.data_root = Path(config.refer_kitti_root)
        self.kitti_images_root = Path(config.kitti_images_root)
        
        # Get all expression files
        self.samples = []
        self._load_samples()
        
        print(f"Found {len(self.samples)} {split} samples")
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found! Check paths:\n  data_root: {self.data_root}\n  kitti_images_root: {self.kitti_images_root}")
    
    def _load_samples(self):
        """Load all samples for the split"""
        expression_root = self.data_root / 'expression'
        
        # List all video directories
        video_dirs = sorted([d for d in expression_root.iterdir() if d.is_dir()])
        
        # Split videos for train/val/test
        if self.split == 'train':
            video_dirs = video_dirs[:15]
        elif self.split == 'val':
            video_dirs = video_dirs[15:18]
        else:  # test
            video_dirs = video_dirs[18:]
        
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
                    
                    # Only include target objects for training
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
        
        # Format for Qwen2.5-VL
        images = [f['image'] for f in frames_data]
        
        # Format tracking ground truth
        gt_tracks = self._format_tracks_for_training(frames_data)
        
        # Create messages - FIX: Assistant should generate raw JSON, not quoted string
        messages = [
            {
                "role": "system",
                "content": "You are an AI assistant for tracking objects in driving scenes. Track objects across multiple frames based on the given description and output the results in JSON format."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Track: {sentence}"},
                ] + [{"type": "image"} for _ in images]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": json.dumps(gt_tracks, separators=(',', ':'))}
                ]
            }
        ]
        
        return {
            'images': images,
            'messages': messages,
            'gt_tracks': gt_tracks,
            'video_id': video_id,
            'expression': sentence
        }
    
    def _format_tracks_for_training(self, frames_data):
        """Format tracking annotations for training"""
        tracks = {}
        
        for frame_idx, frame_data in enumerate(frames_data):
            for box_info in frame_data['boxes']:
                track_id = box_info['track_id']
                if track_id not in tracks:
                    tracks[track_id] = {
                        "track_id": track_id, 
                        "is_target": box_info['is_target'],
                        "trajectory": {}
                    }
                tracks[track_id]["trajectory"][f'frame_{frame_idx}'] = box_info['bbox']
        
        # Convert to list format
        return list(tracks.values())
