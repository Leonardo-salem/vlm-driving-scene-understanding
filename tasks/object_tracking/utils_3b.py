"""
Utils for 3B model evaluation with CORRECT HOTA implementation.

This file contains a corrected HOTA calculation that matches the official
TrackEval implementation used by TempRMOT baseline.

Key differences from original utils.py:
1. Process FRAME-BY-FRAME, not track-by-track
2. Use Hungarian matching per frame
3. DetA = TP / (TP + FN + FP) computed at frame level
4. AssA computed based on track ID consistency across matched detections

Reference: https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py
"""

import json
import numpy as np
from typing import List, Dict
from collections import defaultdict
from scipy.optimize import linear_sum_assignment


def compute_bbox_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two boxes [x1, y1, x2, y2]"""
    if not isinstance(box1, list) or not isinstance(box2, list):
        return 0.0

    if len(box1) < 4 or len(box2) < 4:
        return 0.0

    try:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0
    except Exception as e:
        return 0.0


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
                        'bbox': bbox,
                        'is_target': track_info.get('is_target', False)
                    })

            return tracks
    except Exception as e:
        print(f"Error parsing tracking output: {e}")

    return {}


def calculate_hota_metrics_official(
    all_predictions: List[Dict],
    all_ground_truths: List[List[Dict]],
    alpha: float = 0.5
) -> Dict[str, float]:
    """
    Calculate HOTA metrics matching the official TrackEval implementation.

    Key differences from original implementation:
    1. Process FRAME-BY-FRAME, not track-by-track
    2. Use Hungarian matching per frame
    3. DetA = TP / (TP + FN + FP) computed at frame level
    4. AssA computed based on track ID consistency across matched detections

    Reference: https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py

    Args:
        all_predictions: List of prediction dicts, each mapping track_id -> list of {frame, bbox}
        all_ground_truths: List of GT track lists, each track has {track_id, is_target, trajectory}
        alpha: IoU threshold for matching (default 0.5, official uses range 0.05-0.95)

    Returns:
        Dictionary with HOTA, DetA, AssA, and other metrics
    """
    # Accumulators for HOTA computation
    total_tp = 0
    total_fn = 0
    total_fp = 0
    total_loc_a = 0.0  # Sum of IoUs for matched detections

    # For association accuracy: track match counts
    # Key: (gt_track_id, pred_track_id), Value: number of frame matches
    global_match_counts = defaultdict(int)
    gt_track_det_counts = defaultdict(int)  # How many detections per GT track
    pred_track_det_counts = defaultdict(int)  # How many detections per pred track

    # Process each sample (clip)
    for sample_idx, (pred_tracks, gt_tracks) in enumerate(zip(all_predictions, all_ground_truths)):
        # Skip empty samples
        if not gt_tracks:
            continue

        # Convert predictions to frame-indexed format
        # pred_by_frame[frame_idx] = [(pred_track_id, bbox), ...]
        pred_by_frame = defaultdict(list)
        if isinstance(pred_tracks, dict):
            for pred_track_id, frames in pred_tracks.items():
                for frame_info in frames:
                    if 'bbox' in frame_info and isinstance(frame_info['bbox'], list):
                        frame_idx = frame_info['frame']
                        # Create unique track ID per sample to avoid collisions
                        unique_pred_id = (sample_idx, pred_track_id)
                        pred_by_frame[frame_idx].append((unique_pred_id, frame_info['bbox']))
                        pred_track_det_counts[unique_pred_id] += 1

        # Convert GT to frame-indexed format
        # gt_by_frame[frame_idx] = [(gt_track_id, bbox, is_target), ...]
        gt_by_frame = defaultdict(list)
        for gt_track in gt_tracks:
            gt_track_id = gt_track.get('track_id', 0)
            is_target = gt_track.get('is_target', True)
            trajectory = gt_track.get('trajectory', {})

            # Create unique track ID per sample
            unique_gt_id = (sample_idx, gt_track_id)

            for frame_key, bbox in trajectory.items():
                frame_idx = int(frame_key.split('_')[1])
                gt_by_frame[frame_idx].append((unique_gt_id, bbox, is_target))
                gt_track_det_counts[unique_gt_id] += 1

        # Get all frame indices
        all_frames = set(gt_by_frame.keys()) | set(pred_by_frame.keys())

        # Process each frame
        for frame_idx in all_frames:
            gt_dets = gt_by_frame[frame_idx]  # [(gt_track_id, bbox, is_target), ...]
            pred_dets = pred_by_frame[frame_idx]  # [(pred_track_id, bbox), ...]

            num_gt = len(gt_dets)
            num_pred = len(pred_dets)

            if num_gt == 0:
                # All predictions are false positives
                total_fp += num_pred
                continue

            if num_pred == 0:
                # All GT are false negatives
                total_fn += num_gt
                continue

            # Compute IoU matrix between all GT and pred detections in this frame
            iou_matrix = np.zeros((num_gt, num_pred))
            for i, (gt_id, gt_bbox, _) in enumerate(gt_dets):
                for j, (pred_id, pred_bbox) in enumerate(pred_dets):
                    iou_matrix[i, j] = compute_bbox_iou(gt_bbox, pred_bbox)

            # Hungarian matching to find optimal assignment
            # We want to maximize IoU, so negate for linear_sum_assignment (minimizes)
            row_indices, col_indices = linear_sum_assignment(-iou_matrix)

            # Count TP, FN, FP based on IoU threshold
            matched_gt = set()
            matched_pred = set()

            for gt_idx, pred_idx in zip(row_indices, col_indices):
                iou = iou_matrix[gt_idx, pred_idx]
                if iou >= alpha:
                    # True positive
                    total_tp += 1
                    total_loc_a += iou
                    matched_gt.add(gt_idx)
                    matched_pred.add(pred_idx)

                    # Record track association for AssA calculation
                    gt_track_id = gt_dets[gt_idx][0]
                    pred_track_id = pred_dets[pred_idx][0]
                    global_match_counts[(gt_track_id, pred_track_id)] += 1

            # Unmatched GT = False Negatives
            total_fn += num_gt - len(matched_gt)
            # Unmatched Pred = False Positives
            total_fp += num_pred - len(matched_pred)

    # Calculate Detection metrics
    det_recall = total_tp / max(1, total_tp + total_fn)
    det_precision = total_tp / max(1, total_tp + total_fp)
    det_a = total_tp / max(1, total_tp + total_fn + total_fp)
    loc_a = total_loc_a / max(1, total_tp)

    # Calculate Association Accuracy (AssA)
    # AssA measures how consistently track IDs are maintained
    # For each matched detection, AssA = |matches between same GT-Pred pair| / |total dets for GT + total dets for Pred - matches|
    ass_a_sum = 0.0
    ass_a_count = 0

    for (gt_id, pred_id), match_count in global_match_counts.items():
        if match_count > 0:
            gt_count = gt_track_det_counts[gt_id]
            pred_count = pred_track_det_counts[pred_id]
            # Jaccard-style association score
            ass_score = match_count / max(1, gt_count + pred_count - match_count)
            # Weight by number of matches (each matched detection contributes)
            ass_a_sum += ass_score * match_count
            ass_a_count += match_count

    ass_a = ass_a_sum / max(1, ass_a_count)

    # HOTA = geometric mean of DetA and AssA
    hota = np.sqrt(det_a * ass_a)

    return {
        'HOTA': hota * 100,
        'DetA': det_a * 100,
        'AssA': ass_a * 100,
        'DetPrecision': det_precision * 100,
        'DetRecall': det_recall * 100,
        'LocA': loc_a * 100,
        'num_gt_detections': total_tp + total_fn,
        'num_pred_detections': total_tp + total_fp,
        'num_correct_detections': total_tp,
        'num_fn': total_fn,
        'num_fp': total_fp
    }


def calculate_hota_multi_alpha(
    all_predictions: List[Dict],
    all_ground_truths: List[List[Dict]]
) -> Dict[str, float]:
    """
    Calculate HOTA metrics averaged over multiple IoU thresholds (like official TrackEval).

    Official TrackEval uses alpha values from 0.05 to 0.95 in steps of 0.05.
    We use a simplified version with fewer thresholds for efficiency.

    Args:
        all_predictions: List of prediction dicts
        all_ground_truths: List of GT track lists

    Returns:
        Dictionary with averaged HOTA, DetA, AssA metrics
    """
    # Use representative alpha values (official uses 19 values from 0.05 to 0.95)
    alpha_values = [0.25, 0.5, 0.75]  # Simplified for efficiency

    all_results = []
    for alpha in alpha_values:
        result = calculate_hota_metrics_official(all_predictions, all_ground_truths, alpha=alpha)
        all_results.append(result)

    # Average across all alpha values
    avg_hota = np.mean([r['HOTA'] for r in all_results])
    avg_deta = np.mean([r['DetA'] for r in all_results])
    avg_assa = np.mean([r['AssA'] for r in all_results])
    avg_loca = np.mean([r['LocA'] for r in all_results])

    # Use alpha=0.5 for count statistics
    result_05 = all_results[1]  # alpha=0.5

    return {
        'HOTA': avg_hota,
        'DetA': avg_deta,
        'AssA': avg_assa,
        'LocA': avg_loca,
        'DetPrecision': result_05['DetPrecision'],
        'DetRecall': result_05['DetRecall'],
        'num_gt_detections': result_05['num_gt_detections'],
        'num_pred_detections': result_05['num_pred_detections'],
        'num_correct_detections': result_05['num_correct_detections'],
        'HOTA@0.5': all_results[1]['HOTA'],
        'DetA@0.5': all_results[1]['DetA'],
        'AssA@0.5': all_results[1]['AssA'],
    }


def compute_tracking_iou(pred_tracks, gt_tracks):
    """Compute IoU using Hungarian matching (ID-agnostic) - kept for compatibility"""
    if not pred_tracks or not gt_tracks:
        return 0.0

    # Convert predictions from dict to list format
    pred_list = []
    if isinstance(pred_tracks, dict):
        for track_id, frames in pred_tracks.items():
            trajectory = {}
            for frame_info in frames:
                frame_key = f"frame_{frame_info['frame']}"
                trajectory[frame_key] = frame_info['bbox']
            pred_list.append({'track_id': track_id, 'trajectory': trajectory})
    else:
        pred_list = pred_tracks

    gt_list = gt_tracks if isinstance(gt_tracks, list) else list(gt_tracks.values())

    # Compute pairwise IoUs
    iou_matrix = np.zeros((len(pred_list), len(gt_list)))

    for i, pred_track in enumerate(pred_list):
        for j, gt_track in enumerate(gt_list):
            iou_matrix[i, j] = _compute_track_iou(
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


def _compute_track_iou(pred_trajectory, gt_trajectory):
    """Compute average IoU between two trajectories (both dicts)"""
    frame_ious = []

    for frame_key in gt_trajectory:
        if frame_key in pred_trajectory:
            pred_bbox = pred_trajectory[frame_key]
            gt_bbox = gt_trajectory[frame_key]
            iou = compute_bbox_iou(pred_bbox, gt_bbox)
            frame_ious.append(iou)

    return sum(frame_ious) / len(frame_ious) if frame_ious else 0.0
