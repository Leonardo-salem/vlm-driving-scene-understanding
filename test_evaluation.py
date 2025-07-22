#!/usr/bin/env python3
"""Test object referral evaluation"""

import sys
sys.path.append('.')
import torch
from tasks.object_referral.config import Talk2CarConfig
from core.datasets.talk2car_minimal import get_talk2car_class

# Test 1: Config loading
print("Test 1: Loading configuration...")
config = Talk2CarConfig.from_yaml()
print(f"✓ Config loaded: talk2car_root = {config.talk2car_root}")

# Test 2: Dataset loading
print("\nTest 2: Loading dataset...")
dataset = get_talk2car_class(
    root=config.talk2car_root,
    split='val',
    slim=True
)
print(f"✓ Dataset loaded: {len(dataset)} samples")

# Test 3: Check if model checkpoint exists
print("\nTest 3: Checking model checkpoint...")
from pathlib import Path
model_path = Path("outputs/models/qwen25vl-talk2car-final")
if model_path.exists():
    print(f"✓ Model checkpoint found at: {model_path}")
else:
    print(f"✗ Model checkpoint not found at: {model_path}")

# Test 4: Try loading the dataset with processor
print("\nTest 4: Testing with processor...")
try:
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True)
    from tasks.object_referral.dataset import Talk2CarDataset
    
    dataset_with_proc = Talk2CarDataset(config, split='val', processor=processor)
    sample = dataset_with_proc[0]
    print(f"✓ Dataset with processor works!")
    print(f"  Sample keys: {sample.keys()}")
    print(f"  Command: {sample['messages'][1]['content'][0]['text'][:50]}...")
except Exception as e:
    print(f"✗ Error: {e}")

print("\nAll basic tests completed!")
