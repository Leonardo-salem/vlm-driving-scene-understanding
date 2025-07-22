#!/usr/bin/env python3
"""Test script to verify migration was successful"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

try:
    # Test imports
    from core.datasets.talk2car_minimal import get_talk2car_class
    print("✓ Core dataset import works")
    
    from tasks.object_referral.dataset import Talk2CarDataset
    print("✓ Object referral dataset import works")
    
    # Test data loading
    import yaml
    with open("config/data_paths.yaml", 'r') as f:
        config = yaml.safe_load(f)
    print("✓ Config file loads correctly")
    
    # Test Talk2Car minimal
    dataset = get_talk2car_class(
        root=config['talk2car']['commands'],
        split='val',
        slim=True
    )
    print(f"✓ Talk2Car loads: {len(dataset)} samples")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
