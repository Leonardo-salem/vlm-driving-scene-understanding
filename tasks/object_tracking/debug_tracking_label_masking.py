#!/usr/bin/env python3
"""
Debug label masking for object tracking to find the bug
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility')

import torch
import json
from transformers import Qwen2_5_VLProcessor
from tasks.object_tracking.dataset_fixed import ReferKITTITrackingDatasetFixed
from tasks.object_tracking.train_fixed import collate_fn_multi_object
from tasks.object_tracking.config import TrackingConfig

def debug_tracking_labels():
    """Check what tokens are being trained on"""

    print("="*80)
    print("OBJECT TRACKING - LABEL MASKING DEBUG")
    print("="*80)

    # Load config and processor
    config = TrackingConfig.from_yaml()
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )

    # Load dataset
    train_dataset = ReferKITTITrackingDatasetFixed(
        config=config,
        split='train',
        processor=processor,
        include_all_objects=True
    )

    print(f"\nDataset loaded: {len(train_dataset)} samples")

    # Get a sample
    sample = train_dataset[0]

    print("\n1. SAMPLE INFO:")
    print("-"*40)
    print(f"Images: {len(sample['images'])}")
    print(f"Messages: {len(sample['messages'])}")
    print(f"GT tracks: {len(sample['gt_tracks'])}")

    # Check the assistant message format
    assistant_msg = sample['messages'][2]
    print(f"\n2. ASSISTANT MESSAGE:")
    print("-"*40)
    print(f"Role: {assistant_msg['role']}")
    print(f"Content type: {type(assistant_msg['content'])}")
    print(f"Content (first 200 chars): {str(assistant_msg['content'])[:200]}")

    # Process batch
    batch = collate_fn_multi_object([sample], processor)

    input_ids = batch['input_ids'][0]
    labels = batch['labels'][0]

    print(f"\n3. TOKEN ANALYSIS:")
    print("-"*40)
    print(f"Input length: {len(input_ids)} tokens")
    print(f"Labels length: {len(labels)} tokens")

    # Count masked vs unmasked
    masked = (labels == -100).sum().item()
    unmasked = (labels != -100).sum().item()

    print(f"Masked tokens (-100): {masked}")
    print(f"Unmasked tokens (learning): {unmasked}")
    print(f"Percentage learning: {unmasked/len(labels)*100:.1f}%")

    # Decode what's being learned
    print("\n4. WHAT IS BEING LEARNED:")
    print("-"*40)

    learned_tokens = []
    learned_positions = []

    for i, (input_id, label) in enumerate(zip(input_ids, labels)):
        if label != -100:
            learned_tokens.append(label.item())
            learned_positions.append(i)

    if learned_tokens:
        learned_text = processor.decode(learned_tokens, skip_special_tokens=True)
        print(f"\nLearned text (first 500 chars):")
        print(f"'{learned_text[:500]}'")

        # Check if it's valid JSON
        try:
            parsed = json.loads(learned_text)
            print(f"\n✓ GOOD: Valid JSON with {len(parsed)} objects")
        except:
            print(f"\n✗ WARNING: Not valid JSON (might be partial/incomplete)")

        # Check for is_target and trajectory
        if "is_target" in learned_text:
            print(f"✓ Contains 'is_target'")
        else:
            print(f"✗ Missing 'is_target'")

        if "trajectory" in learned_text:
            print(f"✓ Contains 'trajectory'")
        else:
            print(f"✗ Missing 'trajectory'")

    # Visual representation
    print("\n5. VISUAL TOKEN MASK (first 300 tokens):")
    print("-"*40)
    visual = []
    for i in range(min(300, len(labels))):
        if labels[i] == -100:
            visual.append('_')
        else:
            visual.append('X')

    for i in range(0, len(visual), 50):
        print(f"{i:3d}: {''.join(visual[i:i+50])}")

    print("\nLegend: _ = masked, X = learned")

    # Decode full text to see structure
    print("\n6. FULL TEXT STRUCTURE:")
    print("-"*40)
    full_text = processor.apply_chat_template(
        sample['messages'],
        tokenize=False,
        add_generation_prompt=False
    )

    print(f"Total text length: {len(full_text)} chars")

    # Find assistant position
    assistant_pos = full_text.rfind("<|im_start|>assistant")
    if assistant_pos >= 0:
        print(f"Assistant marker at char: {assistant_pos}")
        print(f"\nText after assistant (first 300 chars):")
        print(full_text[assistant_pos:assistant_pos+300])

    # Check multiple samples
    print("\n7. CHECKING 5 SAMPLES:")
    print("-"*40)

    for idx in range(min(5, len(train_dataset))):
        s = train_dataset[idx]
        b = collate_fn_multi_object([s], processor)
        l = b['labels'][0]
        m = (l == -100).sum().item()
        u = (l != -100).sum().item()

        print(f"Sample {idx}: {m} masked, {u} learned ({u/(m+u)*100:.1f}% learned), {len(s['gt_tracks'])} objects")

    print("\n" + "="*80)
    print("DIAGNOSIS:")
    print("="*80)

    if unmasked < 100:
        print("❌ CRITICAL: Too few tokens being learned!")
        print("   Multi-object JSON should be 100-500 tokens")
    elif learned_tokens:
        print(f"✓ Learning {unmasked} tokens")
        if "is_target" in learned_text and "trajectory" in learned_text:
            print(f"✓ Format looks correct (has is_target and trajectory)")
        else:
            print(f"⚠️  WARNING: Format might be incomplete")

if __name__ == "__main__":
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # CPU only for debugging
    debug_tracking_labels()
