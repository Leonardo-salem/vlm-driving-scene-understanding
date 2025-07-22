#!/usr/bin/env python3
"""Comprehensive test for object tracking module"""

import os
import sys
sys.path.append('.')

import torch
import json
from pathlib import Path

def test_config():
    """Test configuration loading"""
    print("="*50)
    print("TEST 1: Configuration")
    print("="*50)
    
    try:
        from tasks.object_tracking.config import TrackingConfig
        config = TrackingConfig.from_yaml()
        
        print(" Config loaded successfully")
        print(f"  - Refer-KITTI root: {config.refer_kitti_root}")
        print(f"  - KITTI images root: {config.kitti_images_root}")
        print(f"  - Output dir: {config.output_dir}")
        print(f"  - Num frames: {config.num_frames}")
        print(f"  - QLoRA enabled: {config.use_qlora}")
        
        # Check if paths exist
        if not Path(config.refer_kitti_root).exists():
            print(f" ERROR: Refer-KITTI root does not exist: {config.refer_kitti_root}")
            return False
        else:
            print(f" Refer-KITTI root exists")
            
        if not Path(config.kitti_images_root).exists():
            print(f" ERROR: KITTI images root does not exist: {config.kitti_images_root}")
            return False
        else:
            print(f" KITTI images root exists")
            
        return True
        
    except Exception as e:
        print(f" Config test failed: {e}")
        return False

def test_dataset():
    """Test dataset loading"""
    print("\n" + "="*50)
    print("TEST 2: Dataset Loading")
    print("="*50)
    
    try:
        from tasks.object_tracking.config import TrackingConfig
        from tasks.object_tracking.dataset import ReferKITTITrackingDataset
        
        config = TrackingConfig.from_yaml()
        
        # Test train dataset
        print("Loading train dataset...")
        train_dataset = ReferKITTITrackingDataset(
            config=config,
            split='train',
            processor=None
        )
        print(f"✓ Train dataset loaded: {len(train_dataset)} samples")
        
        # Test val dataset
        print("Loading val dataset...")
        val_dataset = ReferKITTITrackingDataset(
            config=config,
            split='val',
            processor=None
        )
        print(f"✓ Val dataset loaded: {len(val_dataset)} samples")
        
        # Test loading a sample
        if len(train_dataset) > 0:
            print("\nTesting sample loading...")
            sample = train_dataset[0]
            
            print(f"✓ Sample loaded successfully:")
            print(f"  - Video ID: {sample['video_id']}")
            print(f"  - Expression: {sample['expression']}")
            print(f"  - Number of frames: {len(sample['images'])}")
            print(f"  - GT tracks: {len(sample['gt_tracks'])}")
            
            # Check images
            for i, img in enumerate(sample['images']):
                print(f"  - Frame {i}: {img.size}")
                
            # Check GT format
            if sample['gt_tracks']:
                print(f"\n  GT track format:")
                print(f"  {json.dumps(sample['gt_tracks'][0], indent=2)}")
        
        return True
        
    except Exception as e:
        print(f" Dataset test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_loading():
    """Test model initialization"""
    print("\n" + "="*50)
    print("TEST 3: Model Setup")
    print("="*50)
    
    try:
        from tasks.object_tracking.config import TrackingConfig
        from tasks.object_tracking.train import setup_model_and_processor
        
        config = TrackingConfig.from_yaml()
        
        print("Setting up model and processor...")
        model, processor = setup_model_and_processor(config)
        
        print(" Model loaded successfully")
        print(f"  - Model type: {type(model).__name__}")
        print(f"  - Device: {next(model.parameters()).device}")
        
        if config.use_qlora:
            print("  - QLoRA configuration:")
            model.print_trainable_parameters()
            
        return True
        
    except Exception as e:
        print(f" Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_collate_function():
    """Test data collation"""
    print("\n" + "="*50)
    print("TEST 4: Data Collation")
    print("="*50)
    
    try:
        from tasks.object_tracking.config import TrackingConfig
        from tasks.object_tracking.dataset import ReferKITTITrackingDataset
        from tasks.object_tracking.utils import collate_fn
        from tasks.object_tracking.train import setup_model_and_processor
        
        config = TrackingConfig.from_yaml()
        _, processor = setup_model_and_processor(config)
        
        dataset = ReferKITTITrackingDataset(
            config=config,
            split='train',
            processor=processor
        )
        
        if len(dataset) > 0:
            # Get a batch
            batch = [dataset[0]]
            
            print("Testing collate function...")
            collated = collate_fn(batch, processor)
            
            print(" Collation successful:")
            print(f"  - Input IDs shape: {collated['input_ids'].shape}")
            print(f"  - Labels shape: {collated['labels'].shape}")
            print(f"  - Pixel values shape: {collated['pixel_values'].shape if 'pixel_values' in collated else 'N/A'}")
            
            # Check if labels are properly masked
            num_masked = (collated['labels'] == -100).sum().item()
            total_tokens = collated['labels'].numel()
            print(f"  - Masked tokens: {num_masked}/{total_tokens} ({num_masked/total_tokens*100:.1f}%)")
            
        return True
        
    except Exception as e:
        print(f" Collation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_training_step():
    """Test a single training step"""
    print("\n" + "="*50)
    print("TEST 5: Training Step")
    print("="*50)
    
    try:
        from tasks.object_tracking.config import TrackingConfig
        from tasks.object_tracking.dataset import ReferKITTITrackingDataset
        from tasks.object_tracking.utils import collate_fn
        from tasks.object_tracking.train import setup_model_and_processor
        
        config = TrackingConfig.from_yaml()
        model, processor = setup_model_and_processor(config)
        
        dataset = ReferKITTITrackingDataset(
            config=config,
            split='train',
            processor=processor
        )
        
        if len(dataset) > 0:
            # Get a batch
            batch = [dataset[0]]
            inputs = collate_fn(batch, processor)
            
            # Remove metadata
            inputs.pop("gt_tracks", None)
            inputs.pop("video_id", None)
            
            # Move to device
            device = next(model.parameters()).device
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            
            print("Running forward pass...")
            with torch.cuda.amp.autocast(enabled=config.fp16 or config.bf16):
                outputs = model(**inputs)
            
            print("✓ Forward pass successful:")
            print(f"  - Loss: {outputs.loss.item():.4f}")
            print(f"  - Loss shape: {outputs.loss.shape}")
            
            # Test backward pass
            print("\nTesting backward pass...")
            outputs.loss.backward()
            print("✓ Backward pass successful")
            
        return True
        
    except Exception as e:
        print(f"✗ Training step test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_inference():
    """Test inference/generation"""
    print("\n" + "="*50)
    print("TEST 6: Inference")
    print("="*50)
    
    try:
        from tasks.object_tracking.config import TrackingConfig
        from tasks.object_tracking.dataset import ReferKITTITrackingDataset
        from tasks.object_tracking.train import setup_model_and_processor
        from tasks.object_tracking.utils import extract_tracks_from_output
        
        config = TrackingConfig.from_yaml()
        model, processor = setup_model_and_processor(config)
        model.eval()
        
        dataset = ReferKITTITrackingDataset(
            config=config,
            split='val',
            processor=processor
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            # Prepare input
            messages = sample['messages'][:2]  # Only user prompt
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = processor(
                text=[text],
                images=sample['images'],
                return_tensors="pt"
            ).to(model.device)
            
            print("Generating tracking output...")
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False
                )
            
            # Decode
            generated = processor.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            print("✓ Generation successful:")
            print(f"  Generated text: {generated[:200]}...")
            
            # Try to parse
            tracks = extract_tracks_from_output(generated)
            print(f"  Parsed tracks: {len(tracks)} tracks found")
            
        return True
        
    except Exception as e:
        print(f"✗ Inference test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("OBJECT TRACKING MODULE TEST SUITE")
    print("="*50)
    
    tests = [
        ("Configuration", test_config),
        ("Dataset Loading", test_dataset),
        ("Model Setup", test_model_loading),
        ("Data Collation", test_collate_function),
        ("Training Step", test_training_step),
        ("Inference", test_inference)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"\n✗ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    
    for test_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{test_name}: {status}")
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n All tests passed! Object tracking module is ready to use.")
    else:
        print("\n Some tests failed. Please fix the issues before proceeding.")

if __name__ == "__main__":
    main()
