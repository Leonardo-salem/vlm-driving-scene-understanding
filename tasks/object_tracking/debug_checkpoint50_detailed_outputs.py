#!/usr/bin/env python3
"""
Detailed debugging of checkpoint-50 outputs
Show EXACTLY what the model generates vs what it should generate
"""

import sys
sys.path.append('/home/ubuntu/vlm-autonomous-mobility')

import torch
import json
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tasks.object_tracking.dataset_fixed import ReferKITTITrackingDatasetFixed
from tasks.object_tracking.config import TrackingConfig
from torch.utils.data import Subset

def debug_detailed_outputs():
    """Show detailed comparison of generated vs ground truth"""

    print("="*80)
    print("CHECKPOINT-50 DETAILED OUTPUT ANALYSIS")
    print("="*80)

    config = TrackingConfig.from_yaml()
    checkpoint_path = "/data/checkpoints/qwen25vl-rmot-multiobject/checkpoint-50"

    # Load processor and model
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )

    print("Loading model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto"
    )

    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()

    # Load dataset
    val_dataset = ReferKITTITrackingDatasetFixed(
        config=config,
        split='val',
        processor=processor,
        include_all_objects=True
    )

    print(f"Dataset loaded: {len(val_dataset)} samples\n")

    # Test on 5 samples
    for idx in range(5):
        sample = val_dataset[idx]

        print(f"\n{'='*80}")
        print(f"SAMPLE {idx}")
        print(f"{'='*80}")

        # Show ground truth info
        gt_tracks = sample['gt_tracks']
        print(f"\nGROUND TRUTH:")
        print(f"  Total objects: {len(gt_tracks)}")
        print(f"  Target objects: {sum(1 for t in gt_tracks if t.get('is_target'))}")

        # Show first 2 GT objects as example
        print(f"\n  First 2 GT objects:")
        for i, track in enumerate(gt_tracks[:2]):
            print(f"    Object {i+1}:")
            print(f"      track_id: {track.get('track_id')}")
            print(f"      is_target: {track.get('is_target')}")
            print(f"      trajectory keys: {list(track.get('trajectory', {}).keys())}")
            if track.get('trajectory'):
                frame0 = track['trajectory'].get('frame_0', [])
                print(f"      frame_0 bbox: {frame0}")

        # Generate prediction
        messages = sample['messages'][:-1]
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

        print(f"\nGENERATING...")
        print(f"  Input tokens: {inputs['input_ids'].shape[1]}")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )

        generated_text = processor.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        print(f"\nGENERATED OUTPUT:")
        print(f"  Length: {len(generated_text)} chars")
        print(f"  Output tokens: {outputs.shape[1] - inputs['input_ids'].shape[1]}")

        # Show the actual generated text
        print(f"\n  RAW OUTPUT:")
        print("-" * 60)
        print(generated_text)
        print("-" * 60)

        # Try to parse
        print(f"\nPARSING ANALYSIS:")

        # Check for JSON structure
        has_open_bracket = '[' in generated_text
        has_close_bracket = ']' in generated_text
        has_open_brace = '{' in generated_text
        has_close_brace = '}' in generated_text

        print(f"  Has '[': {has_open_bracket}")
        print(f"  Has ']': {has_close_bracket}")
        print(f"  Has '{{': {has_open_brace}")
        print(f"  Has '}}': {has_close_brace}")

        # Try to extract JSON
        try:
            start = generated_text.find('[')
            end = generated_text.rfind(']') + 1

            if start >= 0 and end > start:
                json_str = generated_text[start:end]
                print(f"\n  Extracted JSON string ({len(json_str)} chars):")
                print(f"  {json_str[:200]}..." if len(json_str) > 200 else f"  {json_str}")

                try:
                    parsed = json.loads(json_str)
                    print(f"\n  ✓ VALID JSON!")
                    print(f"    Parsed {len(parsed)} objects")

                    # Analyze each object
                    for i, obj in enumerate(parsed[:3]):  # First 3 objects
                        print(f"\n    Object {i+1}:")
                        print(f"      Keys: {list(obj.keys())}")
                        print(f"      track_id: {obj.get('track_id', 'MISSING')}")
                        print(f"      is_target: {obj.get('is_target', 'MISSING')}")

                        traj = obj.get('trajectory')
                        if traj:
                            print(f"      trajectory: {list(traj.keys())}")
                        else:
                            print(f"      trajectory: MISSING")

                    # Count issues
                    missing_track_id = sum(1 for o in parsed if 'track_id' not in o)
                    missing_is_target = sum(1 for o in parsed if 'is_target' not in o)
                    missing_trajectory = sum(1 for o in parsed if 'trajectory' not in o)

                    print(f"\n  ISSUES:")
                    print(f"    Missing track_id: {missing_track_id}/{len(parsed)}")
                    print(f"    Missing is_target: {missing_is_target}/{len(parsed)}")
                    print(f"    Missing trajectory: {missing_trajectory}/{len(parsed)}")

                except json.JSONDecodeError as e:
                    print(f"\n  ✗ JSON PARSE ERROR:")
                    print(f"    Error: {e}")
                    print(f"    Position: {e.pos}")
                    print(f"    Context around error:")

                    error_start = max(0, e.pos - 50)
                    error_end = min(len(json_str), e.pos + 50)
                    context = json_str[error_start:error_end]
                    print(f"    ...{context}...")

            else:
                print(f"\n  ✗ Could not find JSON brackets")

        except Exception as e:
            print(f"\n  ✗ Exception during parsing: {e}")

        # Compare with ground truth format
        print(f"\nCOMPARISON:")
        print(f"  GT objects: {len(gt_tracks)}")

        if has_open_bracket and has_close_bracket:
            try:
                start = generated_text.find('[')
                end = generated_text.rfind(']') + 1
                json_str = generated_text[start:end]
                parsed = json.loads(json_str)
                print(f"  Generated objects: {len(parsed)}")
                print(f"  Coverage: {len(parsed)/len(gt_tracks)*100:.1f}%")
            except:
                print(f"  Generated objects: PARSE ERROR")
        else:
            print(f"  Generated objects: NO VALID JSON")

    print(f"\n{'='*80}")
    print("SUMMARY OF ISSUES")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    debug_detailed_outputs()
