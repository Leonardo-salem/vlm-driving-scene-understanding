import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path
import random

class ReferKITTITrackingDataset(Dataset):
    def __init__(self, data_root, split='train', num_frames=3, processor=None, kitti_images_root=None):
        self.data_root = Path(data_root)
        self.kitti_images_root = Path(kitti_images_root) if kitti_images_root else self.data_root / 'KITTI'
        self.processor = processor
        self.num_frames = num_frames
        self.split = split
        
        # Get all expression files directly
        self.samples = []
        expression_root = self.data_root / 'expression'
        
        # List all video directories
        video_dirs = sorted([d for d in expression_root.iterdir() if d.is_dir()])
        
        # Split videos for train/val/test
        if split == 'train':
            video_dirs = video_dirs[:15]
        elif split == 'val':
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
        
        print(f"Found {len(self.samples)} {split} samples")
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found! Check paths:\n  data_root: {data_root}\n  kitti_images_root: {kitti_images_root}")
            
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
            # Pick a starting point
            start_idx = np.random.randint(0, max(1, len(annotated_frames) - self.num_frames + 1))
            selected_frames = annotated_frames[start_idx:start_idx + self.num_frames]
        else:
            # Use all available frames and pad if needed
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
                    # KITTI format: [class, track_id, x1_norm, y1_norm, w_norm, h_norm]
                    # Convert to pixel coordinates
                    x1 = label[2] * w
                    y1 = label[3] * h
                    x2 = x1 + label[4] * w
                    y2 = y1 + label[5] * h
                    
                    is_target = track_id in ref_track_ids
                    
                    if is_target:  # Only keep target objects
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
        
        # Create messages
        messages = [
            {
                "role": "system",
                "content": "Track objects across video frames based on the given description. Output JSON format with track_id and trajectory."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Track: {sentence}"},
                ] + [{"type": "image"} for _ in images]
            },
            {
                "role": "assistant",
                "content": json.dumps(gt_tracks)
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
                if box_info['is_target']:
                    track_id = box_info['track_id']
                    if track_id not in tracks:
                        tracks[track_id] = {"track_id": track_id, "trajectory": {}}
                    tracks[track_id]["trajectory"][f'frame_{frame_idx}'] = box_info['bbox']
        
        # Convert to list format
        return list(tracks.values())


# Test the dataset
if __name__ == "__main__":
    dataset = ReferKITTITrackingDataset(
        data_root='~/Desktop/seminar/refer-kitti-v2-20250623T143327Z-1-001/refer-kitti-v2',
        split='train',
        num_frames=3,
        kitti_images_root='~/Desktop/seminar/data_tracking_image_2'
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test loading one sample
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"\nFirst sample:")
        print(f"Video ID: {sample['video_id']}")
        print(f"Expression: {sample['expression']}")
        print(f"Number of images: {len(sample['images'])}")
        print(f"GT tracks: {json.dumps(sample['gt_tracks'], indent=2)}")