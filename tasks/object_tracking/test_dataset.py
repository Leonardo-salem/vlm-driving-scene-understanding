#!/usr/bin/env python3
"""Test script to validate object tracking dataset loading"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from transformers import AutoProcessor
import torch

def test_dataset():
    """Test dataset loading and validate samples"""
    
    # Load config
    config = TrackingConfig.from_yaml()
    print(f"Config loaded:")
    print(f"  Refer-KITTI root: {config.refer_kitti_root}")
    print(f"  KITTI images root: {config.kitti_images_root}")
    print(f"  Num frames: {config.num_frames}")
    print()
    
    # Load processor
    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )
    
    # Create dataset
    print("\nCreating training dataset...")
    try:
        train_dataset = ReferKITTITrackingDataset(
            config=config,
            split='train',
            processor=processor
        )
        print(f"✓ Training dataset created with {len(train_dataset)} samples")
    except Exception as e:
        print(f"✗ Error creating dataset: {e}")
        return
    
    # Test loading samples
    print("\nTesting first 3 samples:")
    for i in range(min(3, len(train_dataset))):
        print(f"\n--- Sample {i} ---")
        try:
            sample = train_dataset[i]
            
            # Check basic structure
            print(f"Expression: {sample['expression']}")
            print(f"Number of images: {len(sample['images'])}")
            
            # Check messages format
            if 'messages' in sample:
                print(f"Messages: {len(sample['messages'])} entries")
                for msg in sample['messages']:
                    print(f"  - Role: {msg['role']}")
                    if msg['role'] == 'assistant':
                        # Check if tracking output is properly formatted
                        assistant_content = msg['content']
                        if isinstance(assistant_content, list):
                            assistant_content = assistant_content[0]['text']
                        
                        # Verify it contains track data
                        if '"track_id"' in assistant_content:
                            print("  ✓ Assistant response contains tracking data")
                            # Count tracks
                            track_count = assistant_content.count('"track_id"')
                            print(f"  ✓ Number of tracks: {track_count}")
                        else:
                            print("  ✗ No tracking data found in assistant response")
            
            # Verify only target objects are included
            if 'gt_tracks' in sample:
                print(f"Ground truth tracks: {len(sample['gt_tracks'])} objects")
                for track_id, frames in sample['gt_tracks'].items():
                    print(f"  - Track {track_id}: {len(frames)} frames")
            
        except Exception as e:
            print(f"✗ Error loading sample {i}: {e}")
    
    print("\n" + "="*50)
    print("Dataset validation complete!")
    print("="*50)

if __name__ == "__main__":
    test_dataset()
