import os
import sys
sys.path.append('.')  # Add current directory to path

import json
import torch
from tqdm import tqdm
from pathlib import Path

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from tasks.object_tracking.evaluate import TrackingEvaluator

def generate_and_save_predictions(checkpoint_path=None):
    """Generate predictions for HOTA evaluation"""
    
    # Setup config
    config = TrackingConfig.from_yaml()
    
    # Use provided checkpoint or default
    if checkpoint_path:
        model_path = checkpoint_path
    else:
        # Find latest checkpoint
        output_dir = Path(config.output_dir)
        if output_dir.exists():
            checkpoints = sorted([d for d in output_dir.iterdir() if d.name.startswith('checkpoint-')])
            if checkpoints:
                model_path = str(checkpoints[-1])
                print(f"Using latest checkpoint: {model_path}")
            else:
                model_path = config.output_dir
        else:
            print(f"No model found at {config.output_dir}")
            return
    
    # Load model
    print(f"Loading model from {model_path}...")
    evaluator = TrackingEvaluator(model_path, config)
    
    # Load test dataset
    print("Loading test dataset...")
    test_dataset = ReferKITTITrackingDataset(
        config=config,
        split='test',
        processor=evaluator.processor
    )
    
    print(f"Generating predictions for {len(test_dataset)} test samples...")
    
    # Store predictions
    all_predictions = {}
    video_info = {}
    
    # Generate predictions
    for idx in tqdm(range(len(test_dataset)), desc="Generating predictions"):
        try:
            sample = test_dataset[idx]
            pred_tracks, gt_tracks, output_text = evaluator.evaluate_sample(sample)
            
            # Store predictions
            sample_key = f"{sample['video_id']}_{idx}"
            all_predictions[sample_key] = pred_tracks
            video_info[sample_key] = {
                'video_id': sample['video_id'],
                'expression': sample['expression'],
                'gt_tracks': gt_tracks,
                'num_frames': len(sample['images'])
            }
            
            # Debug first few samples
            if idx < 3:
                print(f"\nSample {idx}:")
                print(f"  Expression: {sample['expression']}")
                print(f"  Predicted tracks: {len(pred_tracks)}")
                print(f"  GT tracks: {len(gt_tracks)}")
                
        except Exception as e:
            print(f"Error on sample {idx}: {e}")
            sample_key = f"{sample.get('video_id', 'unknown')}_{idx}"
            all_predictions[sample_key] = {}
            video_info[sample_key] = {
                'video_id': sample.get('video_id', 'unknown'),
                'expression': sample.get('expression', ''),
                'gt_tracks': [],
                'num_frames': 0
            }
    
    # Save predictions
    output_dir = Path("outputs/predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "model_predictions.json", 'w') as f:
        json.dump(all_predictions, f, indent=2)
    
    with open(output_dir / "video_info.json", 'w') as f:
        json.dump(video_info, f, indent=2)
    
    print(f"\nPredictions saved to {output_dir}")
    print(f"Total samples processed: {len(all_predictions)}")
    
    # Quick stats
    tracks_per_sample = [len(tracks) for tracks in all_predictions.values()]
    print(f"Average tracks per sample: {sum(tracks_per_sample)/len(tracks_per_sample):.2f}")
    
    return str(output_dir)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Path to model checkpoint")
    args = parser.parse_args()
    
    generate_and_save_predictions(args.checkpoint)
