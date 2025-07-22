# tasks/object_tracking/evaluate.py
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from tasks.object_tracking.utils import extract_tracks_from_output, compute_tracking_iou

class TrackingEvaluator:
    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            config.model_id,
            trust_remote_code=True
        )
        
        # Load model
        print(f"Loading model from {model_path}")
        if config.use_qlora:
            # Load base model
            base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config.model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            # Load LoRA weights
            self.model = PeftModel.from_pretrained(base_model, model_path)
            self.model = self.model.merge_and_unload()
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
        
        self.model.eval()
    
    def evaluate_sample(self, sample):
        """Evaluate a single sample"""
        images = sample['images']
        messages = sample['messages'][:2]  # Only user prompt
        gt_tracks = sample['gt_tracks']
        
        # Prepare input
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.pad_token_id
            )
        
        # Decode output
        generated_text = self.processor.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        
        # Extract predictions
        pred_tracks = extract_tracks_from_output(generated_text)
        
        return pred_tracks, gt_tracks, generated_text
    
    def evaluate_dataset(self, dataset):
        """Evaluate entire dataset"""
        all_ious = []
        successful_tracks = 0
        total_samples = 0
        
        for idx in tqdm(range(len(dataset)), desc="Evaluating"):
            sample = dataset[idx]
            
            try:
                pred_tracks, gt_tracks, output_text = self.evaluate_sample(sample)
                
                # Compute metrics
                if pred_tracks and gt_tracks:
                    iou = compute_tracking_iou(pred_tracks, gt_tracks)
                    all_ious.append(iou)
                    
                    if iou > 0.5:
                        successful_tracks += 1
                else:
                    all_ious.append(0.0)
                
                total_samples += 1
                
                # Log sample results
                if idx < 5:
                    print(f"\nSample {idx}:")
                    print(f"Expression: {sample['expression']}")
                    print(f"Predicted tracks: {len(pred_tracks)}")
                    print(f"GT tracks: {len(gt_tracks)}")
                    print(f"IoU: {all_ious[-1]:.3f}")
                    
            except Exception as e:
                print(f"Error on sample {idx}: {e}")
                all_ious.append(0.0)
                total_samples += 1
        
        # Compute final metrics
        metrics = {
            "mean_iou": np.mean(all_ious) if all_ious else 0.0,
            "median_iou": np.median(all_ious) if all_ious else 0.0,
            "success_rate": successful_tracks / max(1, total_samples),
            "total_samples": total_samples
        }
        
        return metrics

def main():
    # Load config
    config = TrackingConfig.from_yaml()
    
    # Path to trained model - use the latest checkpoint
    model_path = "./outputs/models/qwen25vl-tracking/qwen_tracking_finetuned/checkpoint-2100"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
    
    print(f"Found checkpoint at: {model_path}")
    
    # Create evaluator
    evaluator = TrackingEvaluator(model_path, config)
    
    # Load test dataset
    print("Loading test dataset...")
    test_dataset = ReferKITTITrackingDataset(
        config=config,
        split='test',  # or 'val' for validation
        processor=evaluator.processor
    )
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Evaluate
    print("Starting evaluation...")
    metrics = evaluator.evaluate_dataset(test_dataset)
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS:")
    print("="*50)
    print(f"Total samples: {metrics['total_samples']}")
    print(f"Mean IoU: {metrics['mean_iou']:.3f}")
    print(f"Median IoU: {metrics['median_iou']:.3f}")
    print(f"Success rate (IoU > 0.5): {metrics['success_rate']:.1%}")
    
    # Save results
    results_path = os.path.join(config.output_dir, "evaluation_results.json")
    os.makedirs(config.output_dir, exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nResults saved to {results_path}")

if __name__ == "__main__":
    main()
