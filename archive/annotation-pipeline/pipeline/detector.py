"""Method 1: GroundingDINO detection with optimized prompts and threshold tuning."""

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from .utils import build_prompt_string, class_agnostic_nms, map_label_to_class_id


class GroundingDINODetector:
    def __init__(self, config: dict, lora_weights: str | None = None):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = config["model"]["grounding_dino"]

        print(f"Loading GroundingDINO from {model_id}...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)

        # Load LoRA weights if provided (Method 3)
        if lora_weights:
            print(f"Loading LoRA adapter from {lora_weights}...")
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora_weights)
            self.model = self.model.merge_and_unload()

        self.model = self.model.to(self.device)
        self.model.eval()

        # Build prompt string from config
        self.prompts = config["prompts"]
        self.prompt_string = build_prompt_string(self.prompts)
        self.box_threshold = config["thresholds"]["box_threshold"]
        self.text_threshold = config["thresholds"]["text_threshold"]
        self.nms_iou = config["thresholds"]["nms_iou"]
        self.per_class_thresholds = config["thresholds"].get("per_class", {})

        print(f"Prompt: {self.prompt_string}")
        print(f"Box threshold: {self.box_threshold}, Text threshold: {self.text_threshold}")

    @torch.no_grad()
    def detect(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
        """Run detection on a single image.

        Returns:
            boxes_xyxy: (N, 4) array of [x1, y1, x2, y2] pixel coordinates
            scores: (N,) array of confidence scores
            class_ids: list of YOLO class IDs
            labels: list of detected text labels
        """
        inputs = self.processor(
            images=image,
            text=self.prompt_string,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],  # (height, width)
        )[0]

        boxes_xyxy = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels = results["labels"]

        if len(boxes_xyxy) == 0:
            return np.empty((0, 4)), np.empty(0), [], []

        # Map labels to YOLO class IDs
        class_ids = []
        valid_mask = []
        for i, label in enumerate(labels):
            cls_id = map_label_to_class_id(label, self.prompts)
            if cls_id is not None:
                class_ids.append(cls_id)
                valid_mask.append(i)
            # Drop detections that don't match any known class

        boxes_xyxy = boxes_xyxy[valid_mask]
        scores = scores[valid_mask]
        labels = [labels[i] for i in valid_mask]

        # Apply per-class threshold filtering
        if self.per_class_thresholds:
            keep = []
            class_names = list(self.prompts.keys())
            for i, cls_id in enumerate(class_ids):
                class_name = class_names[cls_id]
                threshold = self.per_class_thresholds.get(class_name, self.box_threshold)
                if scores[i] >= threshold:
                    keep.append(i)
            if keep:
                boxes_xyxy = boxes_xyxy[keep]
                scores = scores[keep]
                class_ids = [class_ids[i] for i in keep]
                labels = [labels[i] for i in keep]
            else:
                return np.empty((0, 4)), np.empty(0), [], []

        # Class-agnostic NMS to remove duplicates from overlapping prompts
        boxes_xyxy, scores, class_ids = class_agnostic_nms(
            boxes_xyxy, scores, class_ids, self.nms_iou
        )
        # Rebuild labels list after NMS
        labels = labels[: len(class_ids)]

        return boxes_xyxy, scores, class_ids, labels


class SAHIDetector:
    """Wrapper that runs GroundingDINO with SAHI sliced inference for small objects."""

    def __init__(self, detector: GroundingDINODetector, config: dict):
        self.detector = detector
        self.slice_size = config["sahi"]["slice_size"]
        self.overlap_ratio = config["sahi"]["overlap_ratio"]

    def detect(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
        """Run sliced inference using SAHI."""
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction

        img_w, img_h = image.size
        img_array = np.array(image)

        # We use a callback-based approach: SAHI calls our detector per slice
        all_boxes = []
        all_scores = []
        all_class_ids = []
        all_labels = []

        # Generate slices manually
        slices = self._generate_slices(img_w, img_h)

        for x_off, y_off, slice_w, slice_h in slices:
            # Crop the slice
            crop = image.crop((x_off, y_off, x_off + slice_w, y_off + slice_h))

            # Detect on the slice
            boxes, scores, class_ids, labels = self.detector.detect(crop)

            if len(boxes) == 0:
                continue

            # Offset boxes back to full image coordinates
            boxes[:, 0] += x_off
            boxes[:, 1] += y_off
            boxes[:, 2] += x_off
            boxes[:, 3] += y_off

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_class_ids.extend(class_ids)
            all_labels.extend(labels)

        # Also run on the full image
        full_boxes, full_scores, full_class_ids, full_labels = self.detector.detect(image)
        if len(full_boxes) > 0:
            all_boxes.append(full_boxes)
            all_scores.append(full_scores)
            all_class_ids.extend(full_class_ids)
            all_labels.extend(full_labels)

        if not all_boxes:
            return np.empty((0, 4)), np.empty(0), [], []

        boxes = np.concatenate(all_boxes)
        scores = np.concatenate(all_scores)

        # NMS to merge overlapping detections from different slices
        boxes, scores, all_class_ids = class_agnostic_nms(
            boxes, scores, all_class_ids, self.detector.nms_iou
        )
        all_labels = all_labels[: len(all_class_ids)]

        return boxes, scores, all_class_ids, all_labels

    def _generate_slices(self, img_w: int, img_h: int) -> list[tuple[int, int, int, int]]:
        """Generate overlapping slice coordinates."""
        slices = []
        step = int(self.slice_size * (1 - self.overlap_ratio))
        for y in range(0, img_h, step):
            for x in range(0, img_w, step):
                w = min(self.slice_size, img_w - x)
                h = min(self.slice_size, img_h - y)
                # Skip very small slices
                if w < self.slice_size * 0.3 or h < self.slice_size * 0.3:
                    continue
                slices.append((x, y, w, h))
        return slices
