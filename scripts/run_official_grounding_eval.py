"""
Convert model predictions to Talk2Car official format and run official eval.py.

Our model outputs: normalized (x1, y1), (x2, y2) in [0, 1000] range
Official expects: {command_token: [x0, y0, w, h]} in absolute pixel coords

All Talk2Car images are nuScenes front camera: 1600 x 900 pixels.
"""
import json
import re
import sys
import os

# Constants
IMG_W, IMG_H = 1600, 900
NORM_RANGE = 1000

def parse_bbox_from_text(text):
    """Extract (x1, y1), (x2, y2) from model output text."""
    match = re.search(r'\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)', text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    match = re.search(r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    return None

def denorm_to_pixel_xywh(x1_n, y1_n, x2_n, y2_n):
    """Convert normalized [0,1000] (x1,y1,x2,y2) to pixel [x0,y0,w,h]."""
    x0 = x1_n / NORM_RANGE * IMG_W
    y0 = y1_n / NORM_RANGE * IMG_H
    x2 = x2_n / NORM_RANGE * IMG_W
    y2 = y2_n / NORM_RANGE * IMG_H
    w = x2 - x0
    h = y2 - y0
    return [round(x0), round(y0), round(w), round(h)]

def main():
    pred_file = sys.argv[1] if len(sys.argv) > 1 else 'results/predictions/grounding_test_tmp/generated_predictions.jsonl'
    test_data_file = 'data/processed/grounding_test.json'
    
    # Load test data for command tokens (in order)
    test_data = json.load(open(test_data_file))
    print(f'Loaded {len(test_data)} test samples')
    
    # Load predictions (JSONL from LLaMA-Factory)
    predictions_raw = []
    with open(pred_file) as f:
        for line in f:
            obj = json.loads(line.strip())
            predictions_raw.append(obj)
    print(f'Loaded {len(predictions_raw)} predictions')
    
    assert len(test_data) == len(predictions_raw),         f'Mismatch: {len(test_data)} test vs {len(predictions_raw)} predictions'
    
    # Build official format predictions
    official_preds = {}
    parse_failures = 0
    
    for sample, pred_obj in zip(test_data, predictions_raw):
        # Get command token
        cmd_token = sample['id'].replace('talk2car_', '', 1)
        
        # Get prediction text
        pred_text = pred_obj.get('predict', '')
        
        # Parse bbox
        bbox_norm = parse_bbox_from_text(pred_text)
        if bbox_norm is None:
            parse_failures += 1
            # Default to center of image
            official_preds[cmd_token] = [600, 337, 400, 225]
        else:
            x1_n, y1_n, x2_n, y2_n = bbox_norm
            official_preds[cmd_token] = denorm_to_pixel_xywh(x1_n, y1_n, x2_n, y2_n)
    
    print(f'Parse failures: {parse_failures}/{len(test_data)}')
    print(f'Generated {len(official_preds)} predictions in official format')
    
    # Save official format predictions
    out_file = 'results/predictions/grounding_test_official_format.json'
    with open(out_file, 'w') as f:
        json.dump(official_preds, f)
    print(f'Saved to {out_file}')
    
    # Now load ground truth and run evaluation inline
    # (Using the same logic as official eval.py to avoid import issues)
    import numpy as np
    
    # Load ground truth from test_commands.json
    gt_data = json.load(open('data/raw/talk2car/repo/data/commands/test_commands.json'))
    gt_cmds = gt_data['commands']
    
    ground_truth = {}
    for cmd in gt_cmds:
        cmd_token = cmd['command_token']
        bbox = cmd['2d_box']  # [x0, y0, w, h] in pixels
        ground_truth[cmd_token] = bbox
    
    print(f'Ground truth: {len(ground_truth)} samples')
    
    # Check alignment
    pred_keys = set(official_preds.keys())
    gt_keys = set(ground_truth.keys())
    
    common = pred_keys & gt_keys
    missing_in_pred = gt_keys - pred_keys
    extra_in_pred = pred_keys - gt_keys
    
    print(f'Common: {len(common)}, Missing in pred: {len(missing_in_pred)}, Extra in pred: {len(extra_in_pred)}')
    
    if missing_in_pred:
        print(f'WARNING: {len(missing_in_pred)} GT samples not in predictions!')
    
    # Compute IoU (same as official eval.py)
    def jaccard(a, b):
        lt = np.maximum(a[:, np.newaxis, :2], b[:, :2])
        rb = np.minimum(a[:, np.newaxis, 2:], b[:, 2:])
        inter = np.clip(rb - lt, 0, None)
        area_i = np.prod(inter, axis=2)
        area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
        area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
        area_u = area_a[:, np.newaxis] + area_b - area_i
        return area_i / np.clip(area_u, 1e-7, None)
    
    iou_list = []
    for cmd_token in common:
        gt = ground_truth[cmd_token]
        pred = official_preds[cmd_token]
        gt_xyxy = np.array([gt[0], gt[1], gt[0]+gt[2], gt[1]+gt[3]]).reshape(1, -1)
        pred_xyxy = np.array([pred[0], pred[1], pred[0]+pred[2], pred[1]+pred[3]]).reshape(1, -1)
        iou_list.append(jaccard(gt_xyxy, pred_xyxy).squeeze().item())
    
    print(f'\n=== OFFICIAL TEST SET RESULTS (checkpoint-1200) ===')
    print(f'Mean IoU: {np.mean(iou_list):.4f}')
    
    threshold = np.arange(0.5, 1.0, 0.05).tolist()
    ap_list = []
    for thresh in threshold:
        iou_thresholded = [int(iou > thresh) for iou in iou_list]  # strict > (official)
        ap = np.mean(iou_thresholded)
        ap_list.append(ap)
        print(f'AP{int(100*thresh)}: {ap:.4f} ({ap*100:.2f}%)')
    
    print(f'AP50..95: {np.mean(ap_list):.4f} ({np.mean(ap_list)*100:.2f}%)')
    
    # Save metrics
    metrics = {
        'split': 'test',
        'checkpoint': 'checkpoint-1200',
        'total_samples': len(common),
        'parse_failures': parse_failures,
        'mean_iou': float(np.mean(iou_list)),
        'AP50': float(ap_list[0]),
        'AP50_95': float(np.mean(ap_list)),
    }
    for i, thresh in enumerate(threshold):
        metrics[f'AP{int(100*thresh)}'] = float(ap_list[i])
    
    metrics_file = 'results/metrics/qwen2.5-3b_grounding_qlora_test_official.json'
    os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'\nMetrics saved to {metrics_file}')

if __name__ == '__main__':
    main()
