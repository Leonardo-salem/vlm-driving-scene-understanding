import os
import json
import torch
import numpy as np
import random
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(seed)
    print(f"Inference reproducibility set with seed: {seed}")

def parse_model_output(output: str) -> Optional[Dict]:
    """Parse model output to extract coordinates."""
    # Try to find box pattern
    box_pattern = r'<box>\[\[(\d+),(\d+),(\d+),(\d+)\]\]</box>'
    box_match = re.search(box_pattern, output)
    
    if box_match:
        x1, y1, x2, y2 = map(int, box_match.groups())
        return {
            'type': 'box',
            'coords': [[x1, y1, x2, y2]]
        }
    
    # Try to find polygon pattern
    polygon_pattern = r'<polygon>\[(.*?)\]</polygon>'
    polygon_match = re.search(polygon_pattern, output)
    
    if polygon_match:
        points_str = polygon_match.group(1)
        # Parse points like [x1,y1],[x2,y2],...
        points = []
        point_pattern = r'\[(\d+),(\d+)\]'
        for match in re.finditer(point_pattern, points_str):
            x, y = map(int, match.groups())
            points.append([x, y])
        
        if points:
            return {
                'type': 'polygon',
                'coords': points
            }
    
    return None

def coords_to_mask(coords: Dict, image_size: Tuple[int, int]) -> np.ndarray:
    """Convert coordinates to binary mask."""
    h, w = image_size
    mask = np.zeros((h, w), dtype=np.uint8)
    
    if coords['type'] == 'box':
        x1, y1, x2, y2 = coords['coords'][0]
        # Denormalize from [0, 1000] to image size
        x1 = int(x1 * w / 1000)
        y1 = int(y1 * h / 1000)
        x2 = int(x2 * w / 1000)
        y2 = int(y2 * h / 1000)
        
        # Fill rectangle
        mask[y1:y2, x1:x2] = 255
        
    elif coords['type'] == 'polygon':
        # Convert polygon points
        points = []
        for x, y in coords['coords']:
            x = int(x * w / 1000)
            y = int(y * h / 1000)
            points.append([x, y])
        
        # Fill polygon
        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
    
    return mask

def load_model(checkpoint_path: str, model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"):
    """Load fine-tuned model."""
    processor = Qwen2_5_VLProcessor.from_pretrained(
        checkpoint_path,
        trust_remote_code=True
    )
    
    # Check if it's a merged model or LoRA checkpoint
    config_path = os.path.join(checkpoint_path, "adapter_config.json")
    
    if os.path.exists(config_path):
        # Load base model and LoRA weights
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
        model = PeftModel.from_pretrained(model, checkpoint_path)
        model = model.merge_and_unload()
    else:
        # Load merged model directly
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
    
    model.eval()
    return model, processor

def generate_prediction(
    model,
    processor,
    image: Image.Image,
    command: str,
    max_new_tokens: int = 100,
    temperature: float = 0.1
) -> str:
    """Generate prediction for a single sample."""
    
    # Create conversation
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
    
    # Apply chat template
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Process inputs
    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id
        )
    
    # Decode
    response = processor.decode(outputs[0], skip_special_tokens=False)
    
    # Extract assistant response
    assistant_marker = "<|im_start|>assistant"
    if assistant_marker in response:
        response = response.split(assistant_marker)[-1]
        response = response.replace("<|im_end|>", "").strip()
    
    return response

def evaluate_dataset(
    model,
    processor,
    dataset,
    output_dir: str,
    num_samples: Optional[int] = None
):
    """Evaluate model on dataset and save predictions."""
    
    os.makedirs(output_dir, exist_ok=True)
    predictions = {}
    
    # Limit samples if specified
    indices = range(len(dataset))
    if num_samples:
        indices = range(min(num_samples, len(dataset)))
    
    for idx in tqdm(indices, desc="Generating predictions"):
        sample = dataset[idx]
        
        # Generate prediction
        response = generate_prediction(
            model,
            processor,
            sample['image'],
            sample['command']
        )
        
        # Parse coordinates
        coords = parse_model_output(response)
        
        # Convert to mask
        if coords:
            pred_mask = coords_to_mask(coords, sample['image'].size[::-1])
        else:
            # Fallback: empty mask
            pred_mask = np.zeros(sample['image'].size[::-1], dtype=np.uint8)
        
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
    
    # Save predictions JSON
    with open(os.path.join(output_dir, "predictions.json"), 'w') as f:
        json.dump(predictions, f, indent=2)
    
    return predictions

def calculate_metrics(predictions_dir: str, ground_truth_dir: str):
    """Calculate evaluation metrics."""
    import sys
    sys.path.append("~/test/vlm-autonomous-mobility/tasks/segmentation/Talk2car-Refseg/Talk2car-Refseg")
    from utils.metrics import pointing_game, compute_batch_IOU, recall_at_k, dice_score
    
    # Load predictions and ground truth masks
    pred_files = [f for f in os.listdir(predictions_dir) if f.startswith("pred_")]
    
    ious = []
    dice_scores = []
    pointing_scores = []
    
    for pred_file in pred_files:
        # Get corresponding GT mask
        img_name = pred_file.replace("pred_", "").replace(".png", ".jpg")
        gt_file = f"gt_img_ann_{img_name.replace('img_', '').replace('.jpg', '.png')}"
        
        pred_path = os.path.join(predictions_dir, pred_file)
        gt_path = os.path.join(ground_truth_dir, gt_file)
        
        if not os.path.exists(gt_path):
            continue
        
        # Load masks
        pred_mask = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        
        # Ensure same size
        if pred_mask.shape != gt_mask.shape:
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]))
        
        # Convert to binary
        pred_mask = (pred_mask > 127).astype(np.float32)
        gt_mask = (gt_mask > 127).astype(np.float32)
        
        # Calculate metrics
        iou = compute_batch_IOU(pred_mask[None], gt_mask[None])[0]
        dice = dice_score(pred_mask, gt_mask)
        pointing = pointing_game(pred_mask, gt_mask)
        
        ious.append(iou)
        dice_scores.append(dice)
        pointing_scores.append(pointing)
    
    # Calculate averages
    metrics = {
        'mean_iou': np.mean(ious),
        'mean_dice': np.mean(dice_scores),
        'pointing_game_accuracy': np.mean(pointing_scores),
        'num_samples': len(ious)
    }
    
    return metrics

def main(args):
    # Set reproducibility
    set_reproducibility(args.seed)
    
    # Save inference configuration
    os.makedirs(args.output_dir, exist_ok=True)
    config_path = os.path.join(args.output_dir, "inference_config.json")
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"Inference configuration saved to {config_path}")
    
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
    
    print(f"Evaluating on {args.split} split with {len(dataset)} samples...")
    
    # Generate predictions
    predictions = evaluate_dataset(
        model,
        processor,
        dataset,
        args.output_dir,
        num_samples=args.num_samples
    )
    
    print(f"Predictions saved to {args.output_dir}")
    
    # Calculate metrics if ground truth available
    if args.split != 'test' or args.calculate_metrics:
        print("Calculating metrics...")
        metrics = calculate_metrics(args.output_dir, masks_path)
        
        print("\nEvaluation Results:")
        print(f"Mean IoU: {metrics['mean_iou']:.4f}")
        print(f"Mean Dice: {metrics['mean_dice']:.4f}")
        print(f"Pointing Game Accuracy: {metrics['pointing_game_accuracy']:.4f}")
        print(f"Number of samples: {metrics['num_samples']}")
        
        # Save metrics
        with open(os.path.join(args.output_dir, "metrics.json"), 'w') as f:
            json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned Qwen2.5-VL")
    
    parser.add_argument("--checkpoint_path", type=str, required=True,
                        help="Path to fine-tuned checkpoint")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct",
                        help="Base model ID (for loading LoRA)")
    parser.add_argument("--output_dir", type=str, default="./predictions",
                        help="Output directory for predictions")
    parser.add_argument("--split", type=str, default="val",
                        choices=["train", "val", "test"],
                        help="Dataset split to evaluate")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Number of samples to evaluate (for debugging)")
    parser.add_argument("--resize_images", action="store_true",
                        help="Resize images to 448x448")
    parser.add_argument("--calculate_metrics", action="store_true",
                        help="Calculate metrics even for test split")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    main(args)