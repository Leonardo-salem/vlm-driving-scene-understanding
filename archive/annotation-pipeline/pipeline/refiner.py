"""Method 2: SAM 2 box refinement — tighten GroundingDINO boxes via mask-derived bounding boxes."""

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForMaskGeneration, AutoProcessor


class SAM2Refiner:
    def __init__(self, config: dict):
        model_id = config["model"]["sam2"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading SAM 2 from {model_id}...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMaskGeneration.from_pretrained(model_id)
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def refine_boxes(
        self,
        image: Image.Image,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        class_ids: list[int],
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Refine bounding boxes using SAM 2 masks.

        For each box, prompt SAM 2 with the box, get a segmentation mask,
        and derive a tighter bounding box from the mask contour.

        Returns:
            refined_boxes: (N, 4) tighter bounding boxes
            scores: unchanged
            class_ids: unchanged
        """
        if len(boxes_xyxy) == 0:
            return boxes_xyxy, scores, class_ids

        # Process all boxes as prompts for SAM 2
        input_boxes = [boxes_xyxy.tolist()]  # batch of boxes for one image

        inputs = self.processor(
            images=image,
            input_boxes=input_boxes,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)

        # Get masks — shape: (batch, num_boxes, num_masks, H, W)
        masks = self.processor.post_process_masks(
            outputs.pred_masks,
            inputs["original_sizes"],
        )[0]  # first (only) image

        # Derive tight bounding boxes from masks
        refined_boxes = []
        valid_indices = []

        for i in range(len(boxes_xyxy)):
            # masks[i] has shape (num_masks, H, W) — take the best mask (highest IoU prediction)
            if i < len(masks):
                mask_candidates = masks[i]
                # Pick the mask with highest predicted IoU if available, else first
                if hasattr(outputs, "iou_scores") and outputs.iou_scores is not None:
                    iou_scores = outputs.iou_scores[0][i]
                    best_idx = iou_scores.argmax().item()
                else:
                    best_idx = 0

                mask = mask_candidates[best_idx].cpu().numpy()
                tight_box = self._mask_to_box(mask)

                if tight_box is not None:
                    refined_boxes.append(tight_box)
                    valid_indices.append(i)
                else:
                    # Mask was empty — keep original box
                    refined_boxes.append(boxes_xyxy[i])
                    valid_indices.append(i)
            else:
                refined_boxes.append(boxes_xyxy[i])
                valid_indices.append(i)

        refined_boxes = np.array(refined_boxes)
        return refined_boxes, scores, class_ids

    @staticmethod
    def _mask_to_box(mask: np.ndarray) -> np.ndarray | None:
        """Convert a binary mask to a tight [x1, y1, x2, y2] bounding box."""
        if mask.dtype != bool:
            mask = mask > 0.5

        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        return np.array([x1, y1, x2, y2], dtype=np.float64)
