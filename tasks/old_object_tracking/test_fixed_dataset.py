#!/usr/bin/env python3
"""Test the FIXED dataset format to ensure JSON generation is correct"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from tasks.object_tracking.utils import collate_fn
from transformers import Qwen2_5_VLProcessor
import json

def test_fixed_dataset():
    """Test the fixed dataset format"""
    
    # Load config
    config = TrackingConfig.from_yaml()
    print(f"Testing FIXED dataset format...")
    print(f"Config: {config.num_frames} frames")
    
    # Load processor
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )
    
    # Create dataset  
    train_dataset = ReferKITTITrackingDataset(
        config=config,
        split='train',
        processor=processor
    )
    
    print(f"Dataset size: {len(train_dataset)}")
    
    # Test 3 samples
    for i in range(3):
        print(f"\n{'='*60}")
        print(f"SAMPLE {i+1}")
        print(f"{'='*60}")
        
        sample = train_dataset[i]
        
        print(f"Expression: {sample['expression']}")
        print(f"Images: {len(sample['images'])}")
        print(f"GT tracks: {len(sample['gt_tracks'])}")
        
        # Show messages structure
        messages = sample['messages']
        print(f"\nMessages structure:")
        for j, msg in enumerate(messages):
            print(f"  {j+1}. Role: {msg['role']}")
            if msg['role'] == 'system':
                print(f"     Content: {msg['content'][:100]}...")
            elif msg['role'] == 'user':
                print(f"     Text: {msg['content'][0]['text']}")
                print(f"     Images: {len(msg['content']) - 1}")
            elif msg['role'] == 'assistant':
                content = msg['content'][0]['text']
                print(f"     Content length: {len(content)}")
                print(f"     Content preview: {content[:200]}...")
                
                # Validate JSON
                try:
                    parsed = json.loads(content)
                    print(f"     ✓ Valid JSON with {len(parsed)} tracks")
                    for track in parsed[:2]:  # Show first 2 tracks
                        print(f"       - Track {track['track_id']}: {len(track['trajectory'])} frames")
                except json.JSONDecodeError as e:
                    print(f"     ✗ Invalid JSON: {e}")
        
        # Test collate function
        print(f"\nTesting collate function...")
        batch = [sample]
        try:
            inputs = collate_fn(batch, processor)
            print(f"✓ Collate successful")
            print(f"  Input IDs shape: {inputs['input_ids'].shape}")
            print(f"  Labels shape: {inputs['labels'].shape}")
            
            # Check how many tokens are being trained on
            non_masked = (inputs['labels'][0] != -100).sum().item()
            total = inputs['labels'].shape[1]
            print(f"  Training on {non_masked}/{total} tokens ({non_masked/total*100:.1f}%)")
            
            # Decode the training target
            training_tokens = inputs['labels'][0][inputs['labels'][0] != -100]
            if len(training_tokens) > 0:
                training_text = processor.tokenizer.decode(training_tokens, skip_special_tokens=True)
                print(f"  Training target: {training_text[:100]}...")
                
                # Validate training target is JSON
                try:
                    json.loads(training_text)
                    print(f"  ✓ Training target is valid JSON")
                except json.JSONDecodeError:
                    print(f"  ✗ Training target is NOT valid JSON")
            
        except Exception as e:
            print(f"✗ Collate failed: {e}")
    
    print(f"\n{'='*80}")
    print("DATASET FORMAT TEST COMPLETE")
    print(f"{'='*80}")

if __name__ == "__main__":
    test_fixed_dataset()
