import torch
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from transformers import Trainer
from tqdm import tqdm
from collections import defaultdict

def collate_fn(batch, processor):
    """Fixed collate function for multi-frame tracking"""
    # Handle batch size 1 for now
    item = batch[0]
    
    images = item['images']
    messages = item['messages']
    
    # Apply chat template
    text = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=False
    )
    
    # Process with Qwen
    inputs = processor(
        text=[text],
        images=images,
        return_tensors="pt",
        padding=True
    )
    
    # Create labels - FIXED approach
    labels = inputs["input_ids"].clone()
    
    # Decode to find assistant response
    text_str = processor.tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False)
    
    # Find where assistant response starts - look for the JSON content
    import re
    
    # Look for the JSON array start after assistant marker
    json_pattern = r'<\|im_start\|>assistant\s*\[\s*\{.*?"track_id"'
    match = re.search(json_pattern, text_str, re.DOTALL)
    
    if match:
        # Find start of JSON array
        json_start_pos = text_str.find('[', match.start())
        if json_start_pos > 0:
            # Tokenize prefix to find position
            prefix = text_str[:json_start_pos]
            prefix_tokens = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
            
            # Only train on the JSON output
            labels[:, :len(prefix_tokens)] = -100
        else:
            # Fallback: mask everything except last part
            labels[:, :-200] = -100
    else:
        # Fallback: only train on last 300 tokens (likely contains the JSON)
        labels[:, :-300] = -100
    
    inputs["labels"] = labels
    
    # Add metadata
    inputs["gt_tracks"] = item.get("gt_tracks", [])
    inputs["video_id"] = item.get("video_id", "")
    
    return inputs

def extract_tracks_from_output(output_text: str) -> Dict[int, List[Dict]]:
    """Extract tracking predictions from model output"""
    try:
        # Find JSON array in the output
        start = output_text.find('[{')
        end = output_text.rfind('}]') + 2
        
        if start >= 0 and end > start:
            json_str = output_text[start:end]
            tracks_list = json.loads(json_str)
            
            # Convert to desired format
            tracks = {}
            for track_info in tracks_list:
                track_id = track_info['track_id']
                trajectory = track_info['trajectory']
                
                tracks[track_id] = []
                for frame_key, bbox in trajectory.items():
                    frame_idx = int(frame_key.split('_')[1])
                    tracks[track_id].append({
                        'frame': frame_idx,
                        'bbox': bbox
                    })
            
            return tracks
    except Exception as e:
        print(f"Error parsing tracking output: {e}")
    
    return {}

def compute_tracking_iou(pred_tracks, gt_tracks):
    """Compute IoU using Hungarian matching (ID-agnostic)"""
    if not pred_tracks or not gt_tracks:
        return 0.0
    
    # Convert predictions from dict to list format
    pred_list = []
    if isinstance(pred_tracks, dict):
        for track_id, frames in pred_tracks.items():
            # Convert frame list to trajectory dict
            trajectory = {}
            for frame_info in frames:
                frame_key = f"frame_{frame_info['frame']}"
                trajectory[frame_key] = frame_info['bbox']
            pred_list.append({'track_id': track_id, 'trajectory': trajectory})
    else:
        pred_list = pred_tracks
    
    # GT is already in list format
    gt_list = gt_tracks if isinstance(gt_tracks, list) else list(gt_tracks.values())
    
    # Compute pairwise IoUs
    iou_matrix = np.zeros((len(pred_list), len(gt_list)))
    
    for i, pred_track in enumerate(pred_list):
        for j, gt_track in enumerate(gt_list):
            iou_matrix[i, j] = compute_track_iou(
                pred_track['trajectory'], 
                gt_track['trajectory']
            )
    
    # Greedy matching
    total_iou = 0
    used_gt = set()
    
    for i in range(len(pred_list)):
        if len(used_gt) < len(gt_list):
            best_j = -1
            best_iou = 0
            for j in range(len(gt_list)):
                if j not in used_gt and iou_matrix[i, j] > best_iou:
                    best_iou = iou_matrix[i, j]
                    best_j = j
            
            if best_j >= 0:
                total_iou += best_iou
                used_gt.add(best_j)
    
    return total_iou / max(1, len(gt_list))

def compute_track_iou(pred_trajectory, gt_trajectory):
    """Compute average IoU between two trajectories (both dicts)"""
    frame_ious = []
    
    # Both are dicts with frame_0, frame_1, etc.
    for frame_key in gt_trajectory:
        if frame_key in pred_trajectory:
            pred_bbox = pred_trajectory[frame_key]
            gt_bbox = gt_trajectory[frame_key]
            iou = compute_bbox_iou(pred_bbox, gt_bbox)
            frame_ious.append(iou)
    
    return sum(frame_ious) / len(frame_ious) if frame_ious else 0.0

def compute_bbox_iou(box1: List[float], box2: List[float]) -> float:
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
        print(f"Error in compute_iou: {e}")
        return 0

def calculate_hota_metrics(all_predictions: List[Dict], all_ground_truths: List[List[Dict]]) -> Dict[str, float]:
    """Calculate HOTA metrics for tracking evaluation"""
    total_correct_detections = 0
    total_gt_detections = 0
    total_pred_detections = 0
    association_scores = []
    
    # Process each sample
    for pred_tracks, gt_tracks in zip(all_predictions, all_ground_truths):
        if not pred_tracks or not gt_tracks:
            continue
            
        # Convert pred_tracks to standard format if needed
        if isinstance(pred_tracks, dict):
            pred_format = pred_tracks
        else:
            pred_format = {}
        
        # Count detections
        gt_det_count = sum(len(t['trajectory']) for t in gt_tracks)
        pred_det_count = sum(len(frames) for frames in pred_format.values())
        
        total_gt_detections += gt_det_count
        total_pred_detections += pred_det_count
        
        # Match tracks and calculate association
        for gt_track in gt_tracks:
            best_iou = 0
            gt_traj = gt_track['trajectory']
            
            for pred_id, pred_frames in pred_format.items():
                track_iou = 0
                matches = 0
                
                for pred_frame in pred_frames:
                    frame_key = f"frame_{pred_frame['frame']}"
                    if frame_key in gt_traj:
                        # Check if bbox is valid
                        if 'bbox' not in pred_frame or not isinstance(pred_frame['bbox'], list):
                            continue
                        
                        iou = compute_bbox_iou(pred_frame['bbox'], gt_traj[frame_key])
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

class TrackingTrainer(Trainer):
    """Custom trainer with tracking evaluation metrics"""
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute loss for training"""
        # Remove custom fields that model doesn't expect
        gt_tracks = inputs.pop("gt_tracks", None)
        video_id = inputs.pop("video_id", None)
        
        outputs = model(**inputs)
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Custom evaluation with tracking metrics including HOTA"""
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        
        model = self._wrap_model(self.model, training=False)
        model.eval()
        
        all_ious = []
        all_predictions = []
        all_ground_truths = []
        successful_tracks = 0
        total_samples = 0
        
        for step, inputs in enumerate(tqdm(eval_dataloader, desc="Evaluating")):
            gt_tracks = inputs.pop("gt_tracks", [[]])
            video_id = inputs.pop("video_id", [""])
            total_objects = inputs.pop("total_objects", 0)
            target_objects = inputs.pop("target_objects", 0)

            with torch.no_grad():
                # Generate predictions - NO max_new_tokens limit for JSON (Qwen docs recommendation)
                # Use stop_strings instead to prevent infinite generation
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=4096,  # Very high limit to avoid truncation
                    do_sample=False,
                    repetition_penalty=1.05,  # Reduced from 1.1 - high penalty can stop generation
                    pad_token_id=self.processing_class.tokenizer.eos_token_id,
                    eos_token_id=self.processing_class.tokenizer.eos_token_id,
                    stop_strings=["<|im_end|>"],  # Stop at chat template end
                    tokenizer=self.processing_class.tokenizer  # Required for stop_strings
                )
            
            # Decode outputs
            generated_text = self.processing_class.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )
            
            # Extract tracks and compute IoU
            pred_tracks = extract_tracks_from_output(generated_text)
            
            # Store for HOTA calculation
            all_predictions.append(pred_tracks)
            all_ground_truths.append(gt_tracks[0])
            
            if pred_tracks and gt_tracks[0]:
                iou = compute_tracking_iou(pred_tracks, gt_tracks[0])
                all_ious.append(iou)
                if iou > 0.5:
                    successful_tracks += 1
            else:
                all_ious.append(0.0)
            
            total_samples += 1
        
        # Calculate HOTA metrics
        hota_metrics = calculate_hota_metrics(all_predictions, all_ground_truths)
        
        # Compute metrics
        metrics = {
            f"{metric_key_prefix}_mean_iou": np.mean(all_ious) if all_ious else 0.0,
            f"{metric_key_prefix}_success_rate": successful_tracks / max(1, total_samples),
            f"{metric_key_prefix}_hota": hota_metrics['HOTA'],
            f"{metric_key_prefix}_deta": hota_metrics['DetA'],
            f"{metric_key_prefix}_assa": hota_metrics['AssA'],
            f"{metric_key_prefix}_loss": 0.0  # Placeholder
        }
        
        self.log(metrics)
        return metrics
