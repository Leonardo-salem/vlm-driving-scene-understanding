#!/usr/bin/env python3
"""
Debug why checkpoint-50 generates empty predictions
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility')

import torch
import json
import os
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tasks.object_tracking.dataset_fixed import ReferKITTITrackingDatasetFixed
from tasks.object_tracking.config import TrackingConfig
from torch.utils.data import Subset

def debug_generation():
    """Test generation on checkpoint-50"""

    print("="*80)
    print("CHECKPOINT-50 GENERATION DEBUG")
    print("="*80)

    config = TrackingConfig.from_yaml()
    checkpoint_path = "/data/checkpoints/qwen25vl-rmot-multiobject/checkpoint-50"

    print(f"\nLoading from: {checkpoint_path}")

    # Load processor
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )

    # Load model
    print("Loading base model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto"
    )

    print("Loading checkpoint...")
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()

    # Load dataset
    val_dataset = ReferKITTITrackingDatasetFixed(
        config=config,
        split='val',
        processor=processor,
        include_all_objects=True
    )

    # Test on first 10 samples
    val_subset = Subset(val_dataset, range(min(10, len(val_dataset))))

    print(f"\nTesting on {len(val_subset)} samples")
    print("="*80)

    results = []

    for idx in range(len(val_subset)):
        sample = val_dataset[idx]

        print(f"\n{'='*40}")
        print(f"SAMPLE {idx}")
        print(f"{'='*40}")

        # Get ground truth info
        print(f"GT objects: {len(sample['gt_tracks'])}")

        # Apply chat template
        messages = sample['messages'][:-1]  # Remove assistant
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        print(f"Prompt length: {len(text)} chars")

        # Process
        inputs = processor(
            text=[text],
            images=sample['images'],
            return_tensors="pt"
        ).to(model.device)

        print(f"Input tokens: {inputs['input_ids'].shape[1]}")

        # Generate
        print("Generating...")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )

        # Decode
        generated_text = processor.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        print(f"\nGenerated length: {len(generated_text)} chars")
        print(f"Generated text (first 300 chars):\n{generated_text[:300]}")

        # Try to parse
        try:
            parsed = json.loads(generated_text)
            print(f"\n✓ Valid JSON with {len(parsed)} objects")

            # Check structure
            if len(parsed) > 0:
                first = parsed[0]
                has_track_id = 'track_id' in first
                has_is_target = 'is_target' in first
                has_trajectory = 'trajectory' in first

                print(f"  - has track_id: {has_track_id}")
                print(f"  - has is_target: {has_is_target}")
                print(f"  - has trajectory: {has_trajectory}")

        except Exception as e:
            print(f"\n✗ JSON parsing failed: {e}")
            print(f"  First 100 chars: '{generated_text[:100]}'")

        results.append({
            'sample': idx,
            'gt_objects': len(sample['gt_tracks']),
            'generated_length': len(generated_text),
            'generated_text': generated_text[:500]
        })

        if idx >= 4:  # Stop after 5 samples
            break

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")

    non_empty = sum(1 for r in results if r['generated_length'] > 10)
    print(f"Non-empty generations: {non_empty}/{len(results)}")

    # Check if there's a pattern
    avg_length = sum(r['generated_length'] for r in results) / len(results)
    print(f"Average generation length: {avg_length:.0f} chars")

if __name__ == "__main__":
    debug_generation()
