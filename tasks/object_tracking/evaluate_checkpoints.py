#!/usr/bin/env python3
"""Evaluate tracking checkpoints to get HOTA metrics"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import json
from pathlib import Path
from transformers import (
    Qwen2_5_VLProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig
)
from peft import PeftModel
from tqdm import tqdm
import numpy as np

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from tasks.object_tracking.utils import extract_tracks_from_output, compute_tracking_iou, calculate_hota_metrics

def evaluate_checkpoint(checkpoint_path, config, processor, val_dataset, max_samples=50):
    """Evaluate a single checkpoint"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {checkpoint_path}")
    print(f"{'='*60}")
    
    # Load base model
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
    
    # Load LoRA weights
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()
    
    # Evaluate on subset of validation data
    all_ious = []
    all_predictions = []
    all_ground_truths = []
    successful_tracks = 0
    failed_extractions = 0
    
    print(f"Testing on {min(max_samples, len(val_dataset))} validation samples...")
    
    for i in tqdm(range(min(max_samples, len(val_dataset)))):
        try:
            sample = val_dataset[i]
            images = sample['images']
            messages = sample['messages']
            gt_tracks = sample.get('gt_tracks', [])
            
            # Apply chat template
            text = processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            
            # Process inputs
            inputs = processor(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=True
            ).to(model.device)
            
            # Generate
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
            
            # Extract tracks
            pred_tracks = extract_tracks_from_output(generated_text)
            
            # Store for HOTA calculation
            all_predictions.append(pred_tracks)
            all_ground_truths.append(gt_tracks)
            
            if pred_tracks and gt_tracks:
                iou = compute_tracking_iou(pred_tracks, gt_tracks)
                all_ious.append(iou)
                if iou > 0.5:
                    successful_tracks += 1
            else:
                all_ious.append(0.0)
                if not pred_tracks:
                    failed_extractions += 1
                    
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            all_ious.append(0.0)
            all_predictions.append({})
            all_ground_truths.append([])
            failed_extractions += 1
    
    # Calculate HOTA metrics
    hota_metrics = calculate_hota_metrics(all_predictions, all_ground_truths)
    
    # Calculate other metrics
    mean_iou = np.mean(all_ious) if all_ious else 0.0
    success_rate = successful_tracks / len(all_ious) if all_ious else 0.0
    extraction_rate = (len(all_ious) - failed_extractions) / len(all_ious) if all_ious else 0.0
    
    print(f"\nResults for {Path(checkpoint_path).name}:")
    print(f"  HOTA: {hota_metrics['HOTA']:.1f}%")
    print(f"  DetA: {hota_metrics['DetA']:.1f}%")
    print(f"  AssA: {hota_metrics['AssA']:.1f}%")
    print(f"  Mean IoU: {mean_iou:.4f}")
    print(f"  Success Rate (IoU>0.5): {success_rate:.1%}")
    print(f"  Extraction Rate: {extraction_rate:.1%}")
    print(f"  Samples evaluated: {len(all_ious)}")
    print(f"  Failed extractions: {failed_extractions}")
    
    # Clean up
    del model
    del base_model
    torch.cuda.empty_cache()
    
    return {
        'checkpoint': Path(checkpoint_path).name,
        'hota': hota_metrics['HOTA'],
        'deta': hota_metrics['DetA'],
        'assa': hota_metrics['AssA'],
        'mean_iou': mean_iou,
        'success_rate': success_rate,
        'extraction_rate': extraction_rate,
        'samples': len(all_ious),
        'failed_extractions': failed_extractions
    }

def main():
    config = TrackingConfig.from_yaml()
    
    # Load processor
    print("Loading processor...")
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )
    
    # Load validation dataset
    print("Loading validation dataset...")
    val_dataset = ReferKITTITrackingDataset(
        config=config,
        split='val',
        processor=processor
    )
    print(f"Validation dataset: {len(val_dataset)} samples")
    
    # Find checkpoints
    checkpoint_dir = Path(config.output_dir)
    checkpoints = sorted([d for d in checkpoint_dir.iterdir() 
                         if d.is_dir() and d.name.startswith('checkpoint-')])
    
    if not checkpoints:
        print(f"No checkpoints found in {checkpoint_dir}")
        return
    
    print(f"Found {len(checkpoints)} checkpoints:")
    for cp in checkpoints:
        print(f"  - {cp.name}")
    
    # Evaluate each checkpoint
    results = []
    for checkpoint_path in checkpoints:
        try:
            result = evaluate_checkpoint(checkpoint_path, config, processor, val_dataset)
            results.append(result)
        except Exception as e:
            print(f"Error evaluating {checkpoint_path}: {e}")
    
    # Summary
    print(f"\n{'='*80}")
    print("CHECKPOINT EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"{'Checkpoint':<15} {'HOTA%':<8} {'DetA%':<8} {'AssA%':<8} {'Mean IoU':<10} {'Success%':<10}")
    print(f"{'-'*80}")
    
    for result in results:
        print(f"{result['checkpoint']:<15} {result['hota']:<8.1f} {result['deta']:<8.1f} {result['assa']:<8.1f} "
              f"{result['mean_iou']:<10.4f} {result['success_rate']:<10.1%}")
    
    # Save results
    output_file = checkpoint_dir / "evaluation_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    
    # Best checkpoint
    if results:
        best = max(results, key=lambda x: x['hota'])
        print(f"\nBest checkpoint: {best['checkpoint']} (HOTA: {best['hota']:.1f}%)")

if __name__ == "__main__":
    main()
