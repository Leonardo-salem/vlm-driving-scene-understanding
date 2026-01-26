"""
Inference script for Qwen2.5-VL-3B on Talk2Car test set.
Generates predictions for submission to AICrowd.
Adapted from inference.py for 3B model.
"""
from tasks.object_referral.config import Talk2CarConfig

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import argparse
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tqdm import tqdm
from tasks.object_referral.dataset import (
    Talk2CarConfig, Talk2CarDataset,
    extract_bbox_from_text
)


def main():
    parser = argparse.ArgumentParser(description="Generate test predictions for Talk2Car with 3B model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/extra-volume-300gb/models/qwen25vl-3b-talk2car/checkpoint-800",
        help="Path to the checkpoint to use"
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Base model ID"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: saved in checkpoint directory)"
    )
    args = parser.parse_args()

    # Set default output path
    if args.output is None:
        checkpoint_dir = os.path.dirname(args.checkpoint)
        args.output = os.path.join(checkpoint_dir, "talk2car_test_predictions_3b.json")

    print(f"Loading 3B model: {args.model_id}")
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    print(f"Loading LoRA adapter from: {args.checkpoint}")
    model = PeftModel.from_pretrained(model, args.checkpoint)
    model.eval()
    print("Model loaded successfully!")

    # Load TEST dataset
    config = Talk2CarConfig.from_yaml()
    test_dataset = Talk2CarDataset(config, split="test", processor=processor)
    print(f"Processing {len(test_dataset)} test samples...")

    # Check if partial predictions exist
    if os.path.exists(args.output):
        print(f"Loading existing predictions from {args.output}...")
        with open(args.output, 'r') as f:
            predictions = json.load(f)
        print(f"Loaded {len(predictions)} existing predictions")
    else:
        predictions = {}

    failed_count = 0
    save_interval = 50  # Save every 50 samples

    for idx in tqdm(range(len(test_dataset)), desc="Generating test predictions"):
        try:
            sample = test_dataset[idx]
            command_token = sample['command_token']

            # Skip if already processed
            if command_token in predictions:
                continue

            # Prepare input - only system + user messages
            messages = sample['messages'][:2]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            inputs = processor(
                text=[text],
                images=[sample['image']],
                return_tensors="pt"
            ).to(model.device)

            # Generate
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )

            generated = processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

            # Extract bbox
            pred_bbox = extract_bbox_from_text(generated)

            if pred_bbox:
                # Convert to [x, y, width, height] format required by Talk2Car
                x1, y1, x2, y2 = pred_bbox
                bbox_xywh = [x1, y1, x2-x1, y2-y1]
            else:
                # Default prediction if extraction fails
                bbox_xywh = [800, 450, 100, 100]  # Center of image
                failed_count += 1

            # Add to predictions using command_token as key
            predictions[command_token] = bbox_xywh

            # Save periodically
            if (idx + 1) % save_interval == 0:
                with open(args.output, 'w') as f:
                    json.dump(predictions, f, indent=2)
                print(f"\nSaved {len(predictions)} predictions so far...")

        except Exception as e:
            print(f"\nError on sample {idx}: {e}")
            command_token = test_dataset[idx]['command_token']
            predictions[command_token] = [800, 450, 100, 100]  # Default

    # Save final predictions
    with open(args.output, 'w') as f:
        json.dump(predictions, f, indent=2)

    print(f"\n{'='*60}")
    print("TEST SET INFERENCE COMPLETE - Qwen2.5-VL-3B")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Predictions saved to: {args.output}")
    print(f"Total samples: {len(test_dataset)}")
    print(f"Successful extractions: {len(test_dataset) - failed_count}")
    print(f"Failed extractions: {failed_count}")
    print(f"\nNext steps:")
    print(f"1. Submit {args.output} to: https://www.aicrowd.com/challenges/eccv-2020-commands-4-autonomous-vehicles")
    print(f"2. You'll receive official test set scores")
    print(f"{'='*60}")

    # Show a few predictions for verification
    print("\nSample predictions:")
    for i, (token, bbox) in enumerate(list(predictions.items())[:3]):
        print(f"  {token}: {bbox}")


if __name__ == "__main__":
    main()
