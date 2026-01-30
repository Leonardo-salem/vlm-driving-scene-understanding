"""
Evaluation script for Qwen2.5-VL-3B on Talk2Car Object Referral task.
Adapted from evaluate.py for 3B model evaluation.
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tqdm import tqdm
import numpy as np
import json
from tasks.object_referral.config import Talk2CarConfig
from tasks.object_referral.dataset import (
    Talk2CarDataset,
    extract_bbox_from_text,
    compute_iou
)


def evaluate_checkpoint(checkpoint_path, base_model_id="Qwen/Qwen2.5-VL-3B-Instruct", split="val", save_predictions=True):
    """Evaluate a 3B model checkpoint on Talk2Car dataset."""

    print(f"Loading 3B model: {base_model_id}")
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    print(f"Loading LoRA adapter from: {checkpoint_path}")
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()
    print("Model loaded successfully!")

    # Load dataset
    config = Talk2CarConfig.from_yaml()
    dataset = Talk2CarDataset(config, split=split, processor=processor)

    print(f"\nEvaluating on {len(dataset)} {split} samples...")
    all_ious = []
    all_predictions = {}
    successful_predictions = 0
    failed_extractions = 0

    # Process samples
    for idx in tqdm(range(len(dataset)), desc="Evaluating"):
        try:
            sample = dataset[idx]

            # IMPORTANT: Only use system + user messages, NOT assistant
            # This allows the model to generate the response
            messages = sample['messages'][:2]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            inputs = processor(
                text=[text],
                images=[sample['image']],
                return_tensors="pt"
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )

            generated = processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            pred_bbox = extract_bbox_from_text(generated)

            if pred_bbox:
                gt_bbox = sample['bbox']
                iou = compute_iou(pred_bbox, gt_bbox)
                all_ious.append(iou)
                all_predictions[sample['command_token']] = pred_bbox
                if iou >= 0.5:
                    successful_predictions += 1
            else:
                all_ious.append(0.0)
                all_predictions[sample['command_token']] = [0, 0, 0, 0]
                failed_extractions += 1

        except Exception as e:
            print(f"\nError on sample {idx}: {e}")
            all_ious.append(0.0)

    # Calculate metrics
    ap50 = 100 * successful_predictions / len(dataset)
    mean_iou = np.mean(all_ious)
    median_iou = np.median(all_ious)

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS - Qwen2.5-VL-3B")
    print("="*60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Split: {split}")
    print(f"Total samples: {len(dataset)}")
    print(f"Successful bbox extractions: {len(dataset) - failed_extractions}")
    print(f"Failed bbox extractions: {failed_extractions}")
    print(f"\n*** AP50 (IoU >= 0.5): {successful_predictions}/{len(dataset)} = {ap50:.2f}% ***")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Median IoU: {median_iou:.4f}")

    # IoU distribution
    print("\nIoU Distribution:")
    iou_ranges = [(0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)]
    for low, high in iou_ranges:
        count = sum(1 for iou in all_ious if low <= iou < high)
        print(f"  [{low:.1f}, {high:.1f}): {count} samples ({100*count/len(all_ious):.1f}%)")
    print("="*60)

    # Save predictions
    if save_predictions:
        output_dir = os.path.dirname(checkpoint_path)
        predictions_file = os.path.join(output_dir, f"predictions_{split}_3b.json")
        with open(predictions_file, 'w') as f:
            json.dump(all_predictions, f)
        print(f"\nPredictions saved to: {predictions_file}")

        # Save metrics
        metrics = {
            "checkpoint": checkpoint_path,
            "split": split,
            "ap50": ap50,
            "mean_iou": float(mean_iou),
            "median_iou": float(median_iou),
            "total_samples": len(dataset),
            "successful_extractions": len(dataset) - failed_extractions,
            "failed_extractions": failed_extractions
        }
        metrics_file = os.path.join(output_dir, f"metrics_{split}_3b.json")
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to: {metrics_file}")

    return {
        "ap50": ap50,
        "mean_iou": mean_iou,
        "median_iou": median_iou,
        "predictions": all_predictions
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-VL-3B on Talk2Car")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/extra-volume-300gb/models/qwen25vl-3b-talk2car/checkpoint-800",
        help="Path to the checkpoint to evaluate"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on"
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Base model ID"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save predictions and metrics"
    )

    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        base_model_id=args.model_id,
        split=args.split,
        save_predictions=not args.no_save
    )


if __name__ == "__main__":
    main()
