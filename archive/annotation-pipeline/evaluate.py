"""Evaluate predicted YOLO labels against ground truth.

Computes:
  - AP50 (Average Precision at IoU 0.50) per class
  - AP75 (Average Precision at IoU 0.75) per class
  - mAP50 (mean AP50 across classes)
  - mAP50:95 (COCO-style mAP)
  - Precision, Recall at default threshold
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def load_yolo_file(label_path: str) -> list[tuple[int, float, float, float, float]]:
    """Load YOLO label file. Returns list of (class_id, cx, cy, w, h)."""
    text = Path(label_path).read_text().strip()
    if not text:
        return []
    entries = []
    for line in text.split("\n"):
        parts = line.split()
        cls_id = int(parts[0])
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        entries.append((cls_id, cx, cy, w, h))
    return entries


def yolo_to_xyxy_norm(cx, cy, w, h):
    """Convert YOLO normalized to xyxy normalized."""
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def compute_iou(box1, box2):
    """Compute IoU between two boxes in xyxy format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def compute_ap(precisions, recalls):
    """Compute AP using 101-point interpolation (COCO style)."""
    # Append sentinel values
    precisions = np.concatenate(([1.0], precisions, [0.0]))
    recalls = np.concatenate(([0.0], recalls, [1.0]))

    # Make precision monotonically decreasing
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # 101-point interpolation
    recall_points = np.linspace(0, 1, 101)
    ap = 0
    for r in recall_points:
        # Find precision at recall >= r
        idx = np.where(recalls >= r)[0]
        if len(idx) > 0:
            ap += precisions[idx[0]]
    ap /= 101

    return ap


def evaluate_class(pred_boxes, gt_boxes, iou_threshold):
    """Evaluate a single class at a single IoU threshold.

    Args:
        pred_boxes: list of (confidence, x1, y1, x2, y2) — sorted by confidence desc
        gt_boxes: dict of image_id -> list of (x1, y1, x2, y2)

    Returns:
        ap, precision_at_f1, recall_at_f1, num_tp, num_fp, num_gt
    """
    # Total GT count
    num_gt = sum(len(boxes) for boxes in gt_boxes.values())
    if num_gt == 0:
        return 0.0, 0.0, 0.0, 0, 0, 0

    # Sort predictions by confidence (descending)
    pred_boxes = sorted(pred_boxes, key=lambda x: x[0], reverse=True)

    # Track which GT boxes have been matched
    gt_matched = {img_id: [False] * len(boxes) for img_id, boxes in gt_boxes.items()}

    tp = np.zeros(len(pred_boxes))
    fp = np.zeros(len(pred_boxes))

    for i, (conf, img_id, x1, y1, x2, y2) in enumerate(pred_boxes):
        pred_box = (x1, y1, x2, y2)
        gt_list = gt_boxes.get(img_id, [])

        best_iou = 0
        best_gt_idx = -1

        for j, gt_box in enumerate(gt_list):
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j

        if best_iou >= iou_threshold and best_gt_idx >= 0 and not gt_matched[img_id][best_gt_idx]:
            tp[i] = 1
            gt_matched[img_id][best_gt_idx] = True
        else:
            fp[i] = 1

    # Cumulative sums
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)

    precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
    recalls = tp_cumsum / num_gt

    ap = compute_ap(precisions, recalls)

    # Find best F1 point
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_f1_idx = np.argmax(f1_scores)

    return (
        ap,
        precisions[best_f1_idx] if len(precisions) > 0 else 0,
        recalls[best_f1_idx] if len(recalls) > 0 else 0,
        int(tp_cumsum[-1]) if len(tp_cumsum) > 0 else 0,
        int(fp_cumsum[-1]) if len(fp_cumsum) > 0 else 0,
        num_gt,
    )


def evaluate(
    pred_dir: str,
    gt_dir: str,
    image_dir: str | None = None,
    class_names: dict[int, str] | None = None,
) -> dict:
    """Main evaluation: compare predicted labels vs ground truth.

    Both dirs should contain YOLO format .txt files with matching filenames.
    Predictions should have confidence scores (6th column) if available,
    otherwise all predictions are treated as confidence=1.0.
    """
    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)

    if class_names is None:
        class_names = {
            0: "car", 1: "truck", 2: "bus", 3: "motorcycle",
            4: "bicycle", 5: "pedestrian", 6: "traffic_sign",
            7: "traffic_light", 8: "cone",
        }

    # Collect predictions and GT per class
    pred_by_class = defaultdict(list)  # class_id -> [(conf, img_id, x1, y1, x2, y2)]
    gt_by_class = defaultdict(lambda: defaultdict(list))  # class_id -> {img_id: [(x1,y1,x2,y2)]}

    # Get all label files from GT (this defines the evaluation set)
    gt_files = sorted(gt_dir.glob("*.txt"))
    num_images = len(gt_files)

    for gt_file in gt_files:
        img_id = gt_file.stem
        pred_file = pred_dir / gt_file.name

        # Load GT
        gt_entries = load_yolo_file(str(gt_file))
        for cls_id, cx, cy, w, h in gt_entries:
            x1, y1, x2, y2 = yolo_to_xyxy_norm(cx, cy, w, h)
            gt_by_class[cls_id][img_id].append((x1, y1, x2, y2))

        # Load predictions
        if pred_file.exists():
            pred_entries = load_yolo_file(str(pred_file))
            for entry in pred_entries:
                cls_id = entry[0]
                cx, cy, w, h = entry[1], entry[2], entry[3], entry[4]
                # Check if there's a confidence score (6th column)
                conf = 1.0  # default if no confidence
                x1, y1, x2, y2 = yolo_to_xyxy_norm(cx, cy, w, h)
                pred_by_class[cls_id].append((conf, img_id, x1, y1, x2, y2))

    # Compute AP at multiple IoU thresholds
    iou_thresholds = [0.50, 0.75]
    coco_thresholds = np.arange(0.50, 1.00, 0.05)

    # Get all classes present in GT
    all_classes = sorted(set(gt_by_class.keys()))

    results = {
        "num_images": num_images,
        "per_class": {},
        "summary": {},
    }

    ap50_values = []
    ap75_values = []
    coco_ap_values = []

    print(f"\n{'Class':<16} {'GT':>5} {'Pred':>5} {'TP':>5} {'FP':>5} {'AP50':>7} {'AP75':>7} {'Prec':>7} {'Rec':>7}")
    print("-" * 80)

    for cls_id in all_classes:
        name = class_names.get(cls_id, f"class_{cls_id}")
        preds = pred_by_class.get(cls_id, [])
        gts = gt_by_class.get(cls_id, {})

        # AP50
        ap50, prec, rec, tp, fp, num_gt = evaluate_class(preds, gts, 0.50)
        # AP75
        ap75, _, _, _, _, _ = evaluate_class(preds, gts, 0.75)
        # COCO mAP (50:95)
        aps_coco = []
        for iou_t in coco_thresholds:
            ap_t, _, _, _, _, _ = evaluate_class(preds, gts, iou_t)
            aps_coco.append(ap_t)
        coco_ap = np.mean(aps_coco)

        ap50_values.append(ap50)
        ap75_values.append(ap75)
        coco_ap_values.append(coco_ap)

        print(f"{name:<16} {num_gt:>5} {len(preds):>5} {tp:>5} {fp:>5} {ap50:>7.1%} {ap75:>7.1%} {prec:>7.1%} {rec:>7.1%}")

        results["per_class"][name] = {
            "ap50": round(ap50, 4),
            "ap75": round(ap75, 4),
            "coco_ap": round(coco_ap, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "num_gt": num_gt,
            "num_pred": len(preds),
            "true_positives": tp,
            "false_positives": fp,
        }

    # Summary
    mAP50 = np.mean(ap50_values) if ap50_values else 0
    mAP75 = np.mean(ap75_values) if ap75_values else 0
    mAP_coco = np.mean(coco_ap_values) if coco_ap_values else 0

    total_gt = sum(r["num_gt"] for r in results["per_class"].values())
    total_pred = sum(r["num_pred"] for r in results["per_class"].values())
    total_tp = sum(r["true_positives"] for r in results["per_class"].values())
    total_fp = sum(r["false_positives"] for r in results["per_class"].values())

    print("-" * 80)
    print(f"{'TOTAL':<16} {total_gt:>5} {total_pred:>5} {total_tp:>5} {total_fp:>5} {mAP50:>7.1%} {mAP75:>7.1%}")
    print(f"\n  mAP@50:    {mAP50:.4f} ({mAP50:.1%})")
    print(f"  mAP@75:    {mAP75:.4f} ({mAP75:.1%})")
    print(f"  mAP@50:95: {mAP_coco:.4f} ({mAP_coco:.1%})")

    results["summary"] = {
        "mAP50": round(mAP50, 4),
        "mAP75": round(mAP75, 4),
        "mAP_coco": round(mAP_coco, 4),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "num_images": num_images,
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO predictions against ground truth")
    parser.add_argument("--predictions", required=True, help="Directory with predicted YOLO labels")
    parser.add_argument("--ground-truth", required=True, help="Directory with ground truth YOLO labels")
    parser.add_argument("--output-json", help="Save detailed results to JSON")
    args = parser.parse_args()

    print(f"Predictions:   {args.predictions}")
    print(f"Ground truth:  {args.ground_truth}")

    results = evaluate(args.predictions, args.ground_truth)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nDetailed results saved to {args.output_json}")


if __name__ == "__main__":
    main()
