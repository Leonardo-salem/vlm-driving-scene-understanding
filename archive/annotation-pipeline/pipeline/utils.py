"""Utilities for YOLO format I/O, box conversions, and NMS."""

import os
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def xyxy_to_yolo(boxes_xyxy: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Convert [x1, y1, x2, y2] pixel coordinates to YOLO [cx, cy, w, h] normalized."""
    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return np.stack([cx, cy, w, h], axis=1)


def yolo_to_xyxy(boxes_yolo: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Convert YOLO [cx, cy, w, h] normalized to [x1, y1, x2, y2] pixel coordinates."""
    cx, cy, w, h = boxes_yolo[:, 0], boxes_yolo[:, 1], boxes_yolo[:, 2], boxes_yolo[:, 3]
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return np.stack([x1, y1, x2, y2], axis=1)


def save_yolo_labels(
    boxes_xyxy: np.ndarray,
    class_ids: list[int],
    img_w: int,
    img_h: int,
    output_path: str,
):
    """Save detections as a YOLO format .txt file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if len(boxes_xyxy) == 0:
        Path(output_path).write_text("")
        return
    yolo_boxes = xyxy_to_yolo(boxes_xyxy, img_w, img_h)
    lines = []
    for cls_id, box in zip(class_ids, yolo_boxes):
        cx, cy, w, h = box
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    Path(output_path).write_text("\n".join(lines) + "\n")


def load_yolo_labels(label_path: str, img_w: int, img_h: int):
    """Load YOLO format .txt file, return (boxes_xyxy, class_ids)."""
    text = Path(label_path).read_text().strip()
    if not text:
        return np.empty((0, 4)), []
    lines = text.split("\n")
    class_ids = []
    yolo_boxes = []
    for line in lines:
        parts = line.split()
        class_ids.append(int(parts[0]))
        yolo_boxes.append([float(x) for x in parts[1:5]])
    yolo_boxes = np.array(yolo_boxes)
    boxes_xyxy = yolo_to_xyxy(yolo_boxes, img_w, img_h)
    return boxes_xyxy, class_ids


def class_agnostic_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: list[int],
    iou_threshold: float = 0.5,
):
    """Apply class-agnostic NMS to remove duplicate boxes across all classes."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy, scores, class_ids

    boxes_tensor = torch.tensor(boxes_xyxy, dtype=torch.float32)
    scores_tensor = torch.tensor(scores, dtype=torch.float32)
    keep = torch.ops.torchvision.nms(boxes_tensor, scores_tensor, iou_threshold)
    keep = keep.numpy()

    return boxes_xyxy[keep], scores[keep], [class_ids[i] for i in keep]


def get_image_files(image_dir: str) -> list[str]:
    """Get all image files from a directory."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    image_dir = Path(image_dir)
    files = []
    for f in sorted(image_dir.iterdir()):
        if f.suffix.lower() in extensions:
            files.append(str(f))
    return files


def build_prompt_string(prompts: dict[str, str]) -> str:
    """Build a period-separated prompt string from the config prompts dict."""
    return " . ".join(prompts.values()) + " ."


def map_label_to_class_id(label: str, prompts: dict[str, str]) -> int | None:
    """Map a detected text label back to a YOLO class ID.

    Matches by checking if the detected label is contained in (or contains)
    any of the prompt descriptions.
    """
    label_lower = label.lower().strip()
    # Build reverse map: prompt text -> class name
    class_names = list(prompts.keys())
    for idx, (class_name, prompt_text) in enumerate(prompts.items()):
        prompt_lower = prompt_text.lower()
        # Check if detected label matches the prompt or class name
        if label_lower in prompt_lower or prompt_lower in label_lower:
            return idx
        if label_lower == class_name.lower() or class_name.lower() in label_lower:
            return idx
    return None
