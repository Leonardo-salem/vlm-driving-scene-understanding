# scripts/test_tracking.py
#!/usr/bin/env python3
"""Test object tracking module"""

import sys
sys.path.append('.')
import torch
from tasks.object_tracking.config import TrackingConfig

# Test 1: Config loading
print("Test 1: Loading configuration...")
config = TrackingConfig.from_yaml()
print(f"✓ Config loaded:")
print(f"  refer_kitti_root = {config.refer_kitti_root}")
print(f"  kitti_images_root = {config.kitti_images_root}")

# Test 2: Dataset loading
print("\nTest 2: Loading dataset...")
try:
    from tasks.object_tracking.dataset import ReferKITTITrackingDataset
    
    dataset = ReferKITTITrackingDataset(
        config=config,
        split='train',
        processor=None
    )
    print(f"✓ Dataset loaded: {len(dataset)} samples")
    
    # Test one sample
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"✓ Sample loaded:")
        print(f"  Video ID: {sample['video_id']}")
        print(f"  Expression: {sample['expression']}")
        print(f"  Number of frames: {len(sample['images'])}")
        print(f"  GT tracks: {len(sample['gt_tracks'])}")
except Exception as e:
    print(f"✗ Error: {e}")

# Test 3: Check imports
print("\nTest 3: Testing imports...")
try:
    from tasks.object_tracking.model import QwenTrackingModel
    print("✓ Model module imports correctly")
    
    from tasks.object_tracking.utils import collate_fn, TrackingTrainer
    print("✓ Utils module imports correctly")
    
    from tasks.object_tracking.train import setup_model_and_processor
    print("✓ Training module imports correctly")
    
    from tasks.object_tracking.evaluate import TrackingEvaluator
    print("✓ Evaluation module imports correctly")
except Exception as e:
    print(f"✗ Import error: {e}")

print("\nAll tests completed!")
