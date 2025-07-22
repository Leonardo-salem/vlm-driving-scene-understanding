import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

from datasets.qwen_tracking_dataset_fixed import ReferKITTITrackingDataset
from configs.tracking_config import TrackingConfig
from utils.tracking_metrics import compute_tracking_iou, compute_bbox_iou

class TrackingEvaluator:
    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load processor
        self.processor = Qwen2_5_VLProcessor.from_pretrained(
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
            self.model = self.model.merge_and_unload()  # Merge LoRA weights
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
        
        self.model.eval()
        
    def extract_tracks_from_output(self, output_text):
        """Extract tracking predictions from model output"""
        try:
            # Find JSON array in the output
            start = output_text.find('[{')
            end = output_text.rfind('}]') + 2
            
            if start >= 0 and end > start:
                json_str = output_text[start:end]
                tracks_list = json.loads(json_str)
                
                # Convert list format to dict format
                tracks_dict = {}
                for track_info in tracks_list:
                    track_id = track_info['track_id']
                    trajectory = track_info['trajectory']
                    
                    # Convert trajectory dict to list format
                    tracks_dict[track_id] = []
                    for frame_key, bbox in trajectory.items():
                        frame_idx = int(frame_key.split('_')[1])
                        tracks_dict[track_id].append({
                            'frame': frame_idx,
                            'bbox': bbox
                        })
                
                return tracks_dict
        except Exception as e:
            print(f"Error parsing output: {e}")
            print(f"Output text: {output_text[:200]}...")
        
        return {}
    
    def evaluate_sample(self, sample):
        """Evaluate a single sample"""
        images = sample['images']
        messages = sample['messages'][:2]  # Only user prompt, not assistant response
        gt_tracks = sample['gt_tracks']
        print(f"DEBUG GT type: {type(gt_tracks)}")
        if isinstance(gt_tracks, list) and len(gt_tracks) > 0:
            print(f"DEBUG GT[0]: {gt_tracks[0]}")
        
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
        print(f"DEBUG: Model output: {generated_text[:200]}...") 
        # Extract predictions
        pred_tracks = self.extract_tracks_from_output(generated_text)
        
        return pred_tracks, gt_tracks, generated_text
    
    def evaluate_dataset(self, dataset):
        """Evaluate entire dataset"""
        all_ious = []
        successful_tracks = 0
        total_tracks = 0
        
        for idx in tqdm(range(len(dataset)), desc="Evaluating"):
            sample = dataset[idx]
            
            try:
                pred_tracks, gt_tracks, output_text = self.evaluate_sample(sample)
                
                # Compute metrics
                if pred_tracks:
                    print(f"DEBUG pred_tracks type: {type(pred_tracks)}")
                    print(f"DEBUG pred_tracks sample: {list(pred_tracks.items())[0] if pred_tracks else 'None'}")
                    print(f"DEBUG gt_tracks passed: {type(gt_tracks)}")

                    iou = compute_tracking_iou(pred_tracks, gt_tracks)
                    all_ious.append(iou)
                    
                    # Count successful tracks (IoU > 0.5)
                    if iou > 0.5:
                        successful_tracks += 1
                else:
                    all_ious.append(0.0)
                
                total_tracks += 1
                
                # Log sample results
                if idx < 5:  # Log first 5 samples
                    print(f"\nSample {idx}:")
                    print(f"Expression: {sample['messages'][1]['content'][0]['text']}")
                    print(f"Predicted tracks: {len(pred_tracks)}")
                    print(f"GT tracks: {len(gt_tracks)}")
                    print(f"IoU: {all_ious[-1]:.3f}")
                    
            except Exception as e:
                print(f"Error on sample {idx}: {e}")
                all_ious.append(0.0)
                total_tracks += 1
        
        # Compute final metrics
        metrics = {
            "mean_iou": np.mean(all_ious),
            "median_iou": np.median(all_ious),
            "success_rate": successful_tracks / max(1, total_tracks),
            "total_samples": total_tracks
        }
        
        return metrics

def main():
    config = TrackingConfig()
    
    # Path to trained model
    model_path = config.output_dir
    
    # Create evaluator
    evaluator = TrackingEvaluator(model_path, config)
    
    # Load test dataset
    print("Loading test dataset...")
    test_dataset = ReferKITTITrackingDataset(
        data_root=config.data_root,
        split='test',  # or 'val'
        num_frames=config.num_frames,
        processor=evaluator.processor,
        kitti_images_root=config.kitti_images_root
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
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nResults saved to {results_path}")

if __name__ == "__main__":
    main()
