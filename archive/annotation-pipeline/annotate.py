"""
Auto-annotation pipeline for autonomous driving images.

Usage:
  # Mode 1: GroundingDINO alone (baseline)
  python annotate.py --images ./images --output ./labels_baseline

  # Mode 2: GroundingDINO + SAM 2 box refinement
  python annotate.py --images ./images --output ./labels_sam --use-sam

  # Mode 3: GroundingDINO + LoRA fine-tuned weights
  python annotate.py --images ./images --output ./labels_ft --lora-weights ./checkpoints/lora

  # Mode 4: All methods combined
  python annotate.py --images ./images --output ./labels_full --use-sam --lora-weights ./checkpoints/lora

  # Mode 5: Fine-tune LoRA on corrected data
  python annotate.py --finetune --train-images ./corrected/images --train-labels ./corrected/labels --output ./checkpoints/lora

  # With SAHI for small objects
  python annotate.py --images ./images --output ./labels_sahi --sahi
"""

import argparse
import os
import time

from PIL import Image

from pipeline.detector import GroundingDINODetector, SAHIDetector
from pipeline.utils import get_image_files, load_config, save_yolo_labels


def run_annotation(args, config):
    """Run the auto-annotation pipeline."""
    # Initialize detector (Method 1, optionally with Method 3 LoRA weights)
    detector = GroundingDINODetector(config, lora_weights=args.lora_weights)

    # Wrap with SAHI if requested
    if args.sahi:
        print("SAHI sliced inference enabled")
        detect_fn = SAHIDetector(detector, config).detect
    else:
        detect_fn = detector.detect

    # Initialize SAM 2 refiner if requested (Method 2)
    refiner = None
    if args.use_sam:
        from pipeline.refiner import SAM2Refiner
        refiner = SAM2Refiner(config)

    # Get images
    image_files = get_image_files(args.images)
    if not image_files:
        print(f"No images found in {args.images}")
        return

    os.makedirs(args.output, exist_ok=True)
    print(f"\nProcessing {len(image_files)} images...")
    print(f"  GroundingDINO: ON")
    print(f"  SAM 2 refine:  {'ON' if args.use_sam else 'OFF'}")
    print(f"  LoRA weights:  {args.lora_weights or 'OFF'}")
    print(f"  SAHI:          {'ON' if args.sahi else 'OFF'}")
    print(f"  Output:        {args.output}")
    print()

    total_detections = 0
    start_time = time.time()

    for i, img_path in enumerate(image_files):
        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size
        basename = os.path.splitext(os.path.basename(img_path))[0]

        # Step 1: Detect with GroundingDINO
        boxes, scores, class_ids, labels = detect_fn(image)

        # Step 2: Refine with SAM 2 (optional)
        if refiner is not None and len(boxes) > 0:
            boxes, scores, class_ids = refiner.refine_boxes(image, boxes, scores, class_ids)

        # Step 3: Save as YOLO format
        output_path = os.path.join(args.output, basename + ".txt")
        save_yolo_labels(boxes, class_ids, img_w, img_h, output_path)

        total_detections += len(boxes)
        if (i + 1) % 10 == 0 or (i + 1) == len(image_files):
            elapsed = time.time() - start_time
            fps = (i + 1) / elapsed
            print(f"  [{i + 1}/{len(image_files)}] {fps:.1f} img/s — {total_detections} detections so far")

    elapsed = time.time() - start_time
    print(f"\nDone! {len(image_files)} images in {elapsed:.1f}s ({len(image_files)/elapsed:.1f} img/s)")
    print(f"Total detections: {total_detections}")
    print(f"Labels saved to: {args.output}")


def run_finetune(args, config):
    """Run LoRA fine-tuning on corrected annotations."""
    from pipeline.finetune import finetune_grounding_dino

    if not args.train_images or not args.train_labels:
        print("ERROR: --train-images and --train-labels required for fine-tuning")
        return

    finetune_grounding_dino(
        config=config,
        train_image_dir=args.train_images,
        train_label_dir=args.train_labels,
        output_dir=args.output,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Auto-annotation pipeline with GroundingDINO + SAM 2 + LoRA fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Common args
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--output", required=True, help="Output directory for labels or checkpoints")

    # Annotation mode args
    parser.add_argument("--images", help="Input image directory")
    parser.add_argument("--use-sam", action="store_true", help="Enable SAM 2 box refinement")
    parser.add_argument("--lora-weights", help="Path to LoRA adapter weights")
    parser.add_argument("--sahi", action="store_true", help="Enable SAHI sliced inference")

    # Fine-tuning mode args
    parser.add_argument("--finetune", action="store_true", help="Run LoRA fine-tuning mode")
    parser.add_argument("--train-images", help="Corrected images directory (for fine-tuning)")
    parser.add_argument("--train-labels", help="Corrected YOLO labels directory (for fine-tuning)")

    args = parser.parse_args()

    # Resolve config path relative to script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = args.config if os.path.isabs(args.config) else os.path.join(script_dir, args.config)
    config = load_config(config_path)

    if args.finetune:
        run_finetune(args, config)
    else:
        if not args.images:
            parser.error("--images is required for annotation mode")
        run_annotation(args, config)


if __name__ == "__main__":
    main()
