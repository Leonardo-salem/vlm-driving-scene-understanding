#!/usr/bin/env python3
"""Debug script to see what the model is actually outputting"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from pathlib import Path
from transformers import (
    Qwen2_5_VLProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig
)
from peft import PeftModel

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from tasks.object_tracking.utils import extract_tracks_from_output

def debug_checkpoint(checkpoint_path, config, processor, val_dataset, num_samples=3):
    """Debug a single checkpoint by showing raw outputs"""
    print(f"\n{'='*80}")
    print(f"DEBUGGING: {checkpoint_path}")
    print(f"{'='*80}")
    
    # Load model
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto"
    )
    
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()
    
    for i in range(num_samples):
        print(f"\n--- SAMPLE {i+1} ---")
        try:
            sample = val_dataset[i]
            images = sample['images']
            messages = sample['messages']
            gt_tracks = sample.get('gt_tracks', [])
            
            print(f"Expression: {sample.get('expression', 'N/A')}")
            print(f"GT tracks: {len(gt_tracks) if isinstance(gt_tracks, list) else 'N/A'}")
            
            # Apply chat template
            text = processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            
            print(f"\nInput text length: {len(text)} characters")
            print(f"Input text (last 200 chars): ...{text[-200:]}")
            
            # Process inputs
            inputs = processor(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=True
            ).to(model.device)
            
            print(f"Input IDs shape: {inputs['input_ids'].shape}")
            
            # Generate with different parameters
            generation_configs = [
                {"max_new_tokens": 128, "do_sample": False, "name": "Conservative"},
                {"max_new_tokens": 256, "do_sample": False, "name": "Standard"},
                {"max_new_tokens": 128, "do_sample": False, "repetition_penalty": 1.1, "name": "Anti-repeat"}
            ]
            
            for gen_config in generation_configs:
                print(f"\n--- {gen_config['name']} Generation ---")
                config_copy = gen_config.copy()
                config_name = config_copy.pop('name')
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        pad_token_id=processor.tokenizer.eos_token_id,
                        eos_token_id=processor.tokenizer.eos_token_id,
                        **config_copy
                    )
                
                # Decode
                generated_text = processor.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                
                print(f"Generated text length: {len(generated_text)}")
                print(f"Generated text:\n{generated_text}")
                
                # Try extraction
                try:
                    pred_tracks = extract_tracks_from_output(generated_text)
                    print(f"Extracted tracks: {len(pred_tracks) if pred_tracks else 0}")
                    if pred_tracks:
                        for track_id, frames in pred_tracks.items():
                            print(f"  Track {track_id}: {len(frames)} frames")
                    else:
                        print("  No tracks extracted")
                except Exception as e:
                    print(f"  Extraction failed: {e}")
                
                print("-" * 60)
            
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
    
    # Clean up
    del model
    del base_model
    torch.cuda.empty_cache()

def main():
    config = TrackingConfig.from_yaml()
    
    print("Loading processor...")
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )
    
    print("Loading validation dataset...")
    val_dataset = ReferKITTITrackingDataset(
        config=config,
        split='val',
        processor=processor
    )
    
    # Find checkpoints
    checkpoint_dir = Path(config.output_dir)
    checkpoints = sorted([d for d in checkpoint_dir.iterdir() 
                         if d.is_dir() and d.name.startswith('checkpoint-')])
    
    if not checkpoints:
        print(f"No checkpoints found in {checkpoint_dir}")
        return
    
    print(f"Found checkpoints: {[cp.name for cp in checkpoints]}")
    
    # Debug the most problematic checkpoints
    problem_checkpoints = [
        checkpoint_dir / "checkpoint-200",  # Low extraction rate
        checkpoint_dir / "checkpoint-400",  # Complete failure
    ]
    
    for cp in problem_checkpoints:
        if cp.exists():
            debug_checkpoint(cp, config, processor, val_dataset)
        else:
            print(f"Checkpoint not found: {cp}")

if __name__ == "__main__":
    main()
