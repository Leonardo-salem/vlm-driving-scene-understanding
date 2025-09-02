"""
Evaluation script for Talk2Car-RefSeg model checkpoints.
"""

import os
import json
import torch
import numpy as np
from PIL import Image
import cv2
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor, set_seed
from peft import PeftModel
from dataset import Talk2CarRefSegDataset
from tqdm import tqdm
import argparse
import re
from typing import Dict, List, Tuple, Optional

def set_reproducibility(seed: int):
    """Set seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(seed)

def parse_model_output(output: str) -> Optional[Dict]:
    """Parse model output to extract coordinates."""
    box_pattern = r'<box>\[\[(\d+),(\d+),(\d+),(\d+)\]\]</box>'
    box_match = re.search(box_pattern, output)
    
    if box_match:
        x1, y1, x2, y2 = map(int, box_match.groups())
        return {'type': 'box', 'coords': [[x1, y1, x2, y2]]}
    
    polygon_pattern = r'<polygon>\[(.*?)\]</polygon>'
    polygon_match = re.search(polygon_pattern, output)
    
    if polygon_match:
        points_str = polygon_match.group(1)
        points = []
        point_pattern = r'\[(\d+),(\d+)\]'
        for match in re.finditer(point_pattern, points_str):
            x, y = map(int, match.groups())
            points.append([x, y])
        
        if points:
            return {'type': 'polygon', 'coords': points}
    
    return None

def coords_to_mask(coords: Dict, image_size: Tuple[int, int]) -> np.ndarray:
    """Convert coordinates to binary mask."""
    h, w = image_size
    mask = np.zeros((h, w), dtype=np.uint8)
    
    if coords['type'] == 'box':
        x1, y1, x2, y2 = coords['coords'][0]
        x1 = int(x1 * w / 1000)
        y1 = int(y1 * h / 1000)
        x2 = int(x2 * w / 1000)
        y2 = int(y2 * h / 1000)
        mask[y1:y2, x1:x2] = 255
        
    elif coords['type'] == 'polygon':
        points = []
        for x, y in coords['coords']:
            x = int(x * w / 1000)
            y = int(y * h / 1000)
            points.append([x, y])
        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
    
    return mask

def load_model(checkpoint_path: str, model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"):
    """Load fine-tuned model."""
    processor = Qwen2_5_VLProcessor.from_pretrained(
        checkpoint_path,
        trust_remote_code=True
    )
    
    config_path = os.path.join(checkpoint_path, "adapter_config.json")
    
    if os.path.exists(config_path):
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
        model = PeftModel.from_pretrained(model, checkpoint_path)
        model = model.merge_and_unload()
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
    
    model.eval()
    return model, processor

def generate_prediction(model, processor, image: Image.Image, command: str) -> str:
    """Generate prediction for a single sample."""
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant specialized in autonomous vehicle navigation. "
                      "Given a driving scene image and a navigation command, identify the navigable "
                      "region where the vehicle should go."
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"Navigate according to this command: {command}\n"
                                        f"Identify the navigable region where the vehicle should go."}
            ]
        }
    ]
    
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.1,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id
        )
    
    response = processor.decode(outputs[0], skip_special_tokens=False)
    
    assistant_marker = "<|im_start|>assistant"
    if assistant_marker in response:
        response = response.split(assistant_marker)[-1]
        response = response.replace("<|im_end|>", "").strip()
    
    return response

def calculate_metrics(pred_mask, gt_mask):
    """Calculate IoU, Dice, and Pointing Game metrics."""
    pred_binary = (pred_mask > 127).astype(np.float32)
    gt_binary = (gt_mask > 127).astype(np.float32)
    
    # IoU
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()
    iou = intersection / (union + 1e-6)
    
    # Dice
    dice = 2 * intersection / (pred_binary.sum() + gt_binary.sum() + 1e-6)
    
    # Pointing Game
    if pred_binary.max() > 0:
        y_coords, x_coords = np.where(pred_binary > 0)
        center_y = int(np.mean(y_coords))
        center_x = int(np.mean(x_coords))
        pg = 1 if gt_binary[center_y, center_x] > 0 else 0
    else:
        pg = 0
    
    return iou, dice, pg

def evaluate_dataset(model, processor, dataset, output_dir: str, num_samples: Optional[int] = None):
    """Evaluate model on dataset."""
    os.makedirs(output_dir, exist_ok=True)
    
    predictions = {}
    metrics = {'iou': [], 'dice': [], 'pointing_game': []}
    
    indices = range(len(dataset))
    if num_samples:
        indices = range(min(num_samples, len(dataset)))
    
    for idx in tqdm(indices, desc="Evaluating"):
        sample = dataset[idx]
        
        # Generate prediction
        response = generate_prediction(model, processor, sample['image'], sample['command'])
        
        # Parse coordinates
        coords = parse_model_output(response)
        
        # Convert to mask
        if coords:
            pred_mask = coords_to_mask(coords, sample['image'].size[::-1])
        else:
            pred_mask = np.zeros(sample['image'].size[::-1], dtype=np.uint8)
        
        # Calculate metrics if ground truth available
        if sample['mask'] is not None:
            iou, dice, pg = calculate_metrics(pred_mask, sample['mask'])
            metrics['iou'].append(iou)
            metrics['dice'].append(dice)
            metrics['pointing_game'].append(pg)
        
        # Save prediction
        predictions[sample['id']] = {
            'command': sample['command'],
            'img_name': sample['img_name'],
            'response': response,
            'parsed_coords': coords
        }
        
        # Save mask
        mask_path = os.path.join(output_dir, f"pred_{sample['img_name'].replace('.jpg', '.png')}")
        cv2.imwrite(mask_path, pred_mask)
    
    # Save predictions
    with open(os.path.join(output_dir, "predictions.json"), 'w') as f:
        json.dump(predictions, f, indent=2)
    
    # Calculate and save metrics
    if metrics['iou']:
        results = {
            'mean_iou': np.mean(metrics['iou']),
            'mean_dice': np.mean(metrics['dice']),
            'pointing_game_accuracy': np.mean(metrics['pointing_game']),
            'num_samples': len(metrics['iou'])
        }
        
        print("\n=== Evaluation Results ===")
        print(f"Mean IoU: {results['mean_iou']:.4f} ({results['mean_iou']*100:.2f}%)")
        print(f"Mean Dice: {results['mean_dice']:.4f} ({results['mean_dice']*100:.2f}%)")
        print(f"Pointing Game: {results['pointing_game_accuracy']:.4f} ({results['pointing_game_accuracy']*100:.2f}%)")
        print(f"Number of samples: {results['num_samples']}")
        
        with open(os.path.join(output_dir, "metrics.json"), 'w') as f:
            json.dump(results, f, indent=2)
    
    return predictions

def main():
    parser = argparse.ArgumentParser(description="Evaluate Talk2Car-RefSeg model")
    
    parser.add_argument("--checkpoint_path", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct",
                        help="Base model ID")
    parser.add_argument("--output_dir", type=str, default="./evaluation_results",
                        help="Output directory")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Dataset split")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to evaluate")
    parser.add_argument("--resize_images", action="store_true",
                        help="Resize images to 448x448")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Set reproducibility
    set_reproducibility(args.seed)
    
    # Save configuration
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "eval_config.json"), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    
    # Load model
    print(f"Loading model from {args.checkpoint_path}...")
    model, processor = load_model(args.checkpoint_path, args.model_id)
    
    # Setup dataset
    json_path = "~/test/vlm-autonomous-mobility/tasks/segmentation/Talk2car-Refseg/Talk2car-Refseg/dataloader/talk2car_w_rpn_no_duplicates.json"
    imgs_path = "~/Desktop/seminar/LingoQA/extracted/imgs"
    masks_path = "~/Desktop/seminar/LingoQA/extracted/val_masks_new"
    
    dataset = Talk2CarRefSegDataset(
        json_path=json_path,
        imgs_path=imgs_path,
        masks_path=masks_path,
        split=args.split,
        image_size=(448, 448) if args.resize_images else None,
        use_polygons=False
    )
    
    print(f"Evaluating on {args.split} split with {args.num_samples} samples...")
    
    # Evaluate
    evaluate_dataset(model, processor, dataset, args.output_dir, args.num_samples)
    
    print(f"\nResults saved to {args.output_dir}")

if __name__ == "__main__":
    main()