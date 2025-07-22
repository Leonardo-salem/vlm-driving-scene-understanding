#!/usr/bin/env python3
"""Simple HOTA evaluation without TrackEval complexity"""

import json
import numpy as np
from pathlib import Path
import argparse

def calculate_hota_metrics(predictions_file, video_info_file):
    """Simple HOTA-style metrics without TrackEval complexity"""
    
    # Load data
    with open(predictions_file, 'r') as f:
        predictions = json.load(f)
    
    with open(video_info_file, 'r') as f:
        video_info = json.load(f)
    
    # Calculate metrics
    total_correct_detections = 0
    total_gt_detections = 0
    total_pred_detections = 0
    association_scores = []
    
    for sample_key, pred_tracks in predictions.items():
        gt_tracks = video_info[sample_key]['gt_tracks']
        
        # Count detections
        gt_det_count = sum(len(t['trajectory']) for t in gt_tracks)
        pred_det_count = sum(len(frames) for frames in pred_tracks.values())
        
        total_gt_detections += gt_det_count
        total_pred_detections += pred_det_count
        
        # Match tracks and calculate association
        for gt_track in gt_tracks:
            best_iou = 0
            gt_traj = gt_track['trajectory']
            
            for pred_id, pred_frames in pred_tracks.items():
                track_iou = 0
                matches = 0
                
                for pred_frame in pred_frames:
                    frame_key = f"frame_{pred_frame['frame']}"
                    if frame_key in gt_traj:
                        # Skip if bbox is invalid
                        if 'bbox' not in pred_frame or not isinstance(pred_frame['bbox'], list):
                            continue
                        
                        iou = compute_iou(pred_frame['bbox'], gt_traj[frame_key])
                        if iou > 0.5:
                            track_iou += iou
                            matches += 1
                
                if matches > 0:
                    avg_iou = track_iou / matches
                    best_iou = max(best_iou, avg_iou)
            
            if best_iou > 0:
                association_scores.append(best_iou)
                total_correct_detections += 1
    
    # Calculate final metrics
    det_precision = total_correct_detections / max(1, total_pred_detections)
    det_recall = total_correct_detections / max(1, total_gt_detections)
    det_a = 2 * (det_precision * det_recall) / max(0.001, det_precision + det_recall)
    
    ass_a = np.mean(association_scores) if association_scores else 0
    
    hota = np.sqrt(det_a * ass_a)
    
    print("\n" + "="*60)
    print("SIMPLIFIED TRACKING METRICS:")
    print("="*60)
    print(f"Total test samples evaluated: {len(predictions)}")
    print(f"Detection Precision: {det_precision*100:.2f}%")
    print(f"Detection Recall: {det_recall*100:.2f}%")
    print(f"Detection Accuracy (DetA): {det_a*100:.2f}%")
    print(f"Association Accuracy (AssA): {ass_a*100:.2f}%")
    print(f"HOTA Score: {hota*100:.2f}%")
    print("="*60)
    
    return {
        'HOTA': hota * 100,
        'DetA': det_a * 100,
        'AssA': ass_a * 100,
        'DetPrecision': det_precision * 100,
        'DetRecall': det_recall * 100,
        'num_gt_detections': total_gt_detections,
        'num_pred_detections': total_pred_detections,
        'num_correct_detections': total_correct_detections
    }

def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]"""
    if not isinstance(box1, list) or not isinstance(box2, list):
        return 0
    
    if len(box1) < 4 or len(box2) < 4:
        return 0
    
    try:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    except Exception as e:
        return 0

def main():
    parser = argparse.ArgumentParser(description="Calculate HOTA metrics for tracking")
    parser.add_argument("--predictions", type=str, 
                       default="outputs/predictions/model_predictions.json",
                       help="Path to model predictions JSON")
    parser.add_argument("--video-info", type=str,
                       default="outputs/predictions/video_info.json", 
                       help="Path to video info JSON")
    parser.add_argument("--output", type=str,
                       default="outputs/predictions/hota_results.json",
                       help="Path to save results")
    
    args = parser.parse_args()
    
    # Check files exist
    if not Path(args.predictions).exists():
        print(f"Error: Predictions file not found: {args.predictions}")
        print("Run generate_predictions_for_hota.py first!")
        return
    
    if not Path(args.video_info).exists():
        print(f"Error: Video info file not found: {args.video_info}")
        return
    
    # Calculate metrics
    results = calculate_hota_metrics(args.predictions, args.video_info)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")

if __name__ == "__main__":
    main()
