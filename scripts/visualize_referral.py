"""
Visualize Talk2Car predictions for demo/verification
Usage: python visualize_predictions.py --checkpoint_path ./qwen25vl-talk2car-optimized/checkpoint-25
"""

import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import random
import argparse
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

# Import your existing functions
from tasks.object_referral.dataset import (
    Talk2CarConfig, Talk2CarDataset, extract_bbox_from_text, compute_iou
)

def load_model_and_processor(checkpoint_path, config):
    """Load model from checkpoint"""
    print(f"Loading model from {checkpoint_path}")
    
    # Load processor
    processor = AutoProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True,
        padding_side='left'
    )
    
    # Load base model and LoRA weights
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()
    
    return model, processor

def visualize_single_prediction(model, processor, sample, save_path=None, show=True):
    """Visualize a single prediction"""
    # Load image
    img_path = sample['img_path']
    image = Image.open(img_path).convert('RGB')
    command = sample['command']
    gt_bbox = sample['gt_bbox']  # [x1, y1, x2, y2]
    
    # Prepare input
    messages = [
        {
            "role": "system",
            "content": "You are an AI assistant for autonomous vehicles. Given an image and a natural language command, identify the referred object by providing its bounding box coordinates in JSON format."
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"Identify the object referenced by this command and provide its bounding box coordinates: \"{command}\""}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    ).to(model.device)
    
    # Generate prediction
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False
        )
    
    # Decode output
    output_text = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    pred_bbox = extract_bbox_from_text(output_text)
    
    # Calculate IoU
    iou = compute_iou(pred_bbox, gt_bbox) if pred_bbox else 0
    
    # Visualize
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)
    
    # Draw ground truth bbox (green)
    gt_rect = patches.Rectangle(
        (gt_bbox[0], gt_bbox[1]), 
        gt_bbox[2] - gt_bbox[0], 
        gt_bbox[3] - gt_bbox[1],
        linewidth=3, 
        edgecolor='green', 
        facecolor='none',
        label='Ground Truth'
    )
    ax.add_patch(gt_rect)
    
    # Draw predicted bbox (red if IoU < 0.5, yellow if IoU >= 0.5)
    if pred_bbox:
        color = 'yellow' if iou >= 0.5 else 'red'
        pred_rect = patches.Rectangle(
            (pred_bbox[0], pred_bbox[1]), 
            pred_bbox[2] - pred_bbox[0], 
            pred_bbox[3] - pred_bbox[1],
            linewidth=3, 
            edgecolor=color, 
            facecolor='none',
            linestyle='--',
            label=f'Prediction (IoU={iou:.3f})'
        )
        ax.add_patch(pred_rect)
    
    # Add text
    ax.set_title(f'Command: "{command}"', fontsize=14, wrap=True)
    ax.legend(loc='upper right')
    ax.axis('off')
    
    # Add IoU text
    iou_color = 'green' if iou >= 0.5 else 'red'
    ax.text(10, 30, f'IoU: {iou:.3f}', fontsize=16, color=iou_color, 
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()
    
    return iou, pred_bbox, output_text

def create_demo_video_frames(model, processor, dataset, num_samples=20, output_dir="demo_frames"):
    """Create frames for a demo video"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Get random samples
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    results = []
    for i, idx in enumerate(indices):
        print(f"Processing sample {i+1}/{num_samples}")
        
        sample_data = dataset[idx]
        sample = {
            'img_path': os.path.join(dataset.config.talk2car_root, "images", 
                                   dataset.dataset.commands[idx].t2c_image_name),
            'command': dataset.dataset.commands[idx].command,
            'gt_bbox': sample_data['bbox']
        }
        
        save_path = f"{output_dir}/frame_{i:03d}.png"
        iou, pred_bbox, output = visualize_single_prediction(
            model, processor, sample, save_path=save_path, show=False
        )
        
        results.append({
            'command': sample['command'],
            'iou': iou,
            'success': iou >= 0.5
        })
        
        print(f"  Command: {sample['command'][:50]}...")
        print(f"  IoU: {iou:.3f} {'✓' if iou >= 0.5 else '✗'}")
    
    # Create summary
    success_rate = sum(r['success'] for r in results) / len(results)
    print(f"\nDemo Summary:")
    print(f"Success rate (IoU >= 0.5): {success_rate:.1%}")
    print(f"Frames saved to: {output_dir}/")
    print(f"\nTo create a video, use:")
    print(f"ffmpeg -r 2 -i {output_dir}/frame_%03d.png -c:v libx264 -vf fps=2 -pix_fmt yuv420p demo_video.mp4")
    
    return results

def interactive_demo(model, processor, dataset):
    """Run interactive demo - show predictions one by one"""
    print("Interactive Demo - Press Enter for next image, 'q' to quit")
    
    for i in range(len(dataset)):
        sample_data = dataset[i]
        sample = {
            'img_path': os.path.join(dataset.config.talk2car_root, "images", 
                                   dataset.dataset.commands[i].t2c_image_name),
            'command': dataset.dataset.commands[i].command,
            'gt_bbox': sample_data['bbox']
        }
        
        print(f"\nSample {i+1}")
        print(f"Command: {sample['command']}")
        
        iou, pred_bbox, output = visualize_single_prediction(
            model, processor, sample, show=True
        )
        
        user_input = input("\nPress Enter for next image, 'q' to quit: ")
        if user_input.lower() == 'q':
            break

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, required=True,
                       help="Path to checkpoint")
    parser.add_argument("--mode", type=str, choices=['interactive', 'video', 'both'], 
                       default='both', help="Demo mode")
    parser.add_argument("--num_samples", type=int, default=20,
                       help="Number of samples for video mode")
    parser.add_argument("--split", type=str, default="val",
                       help="Dataset split to use")
    args = parser.parse_args()
    
    # Setup config
    config = Talk2CarConfig(
        talk2car_root="/home/ubuntu/vlm_autonomous_mobility/data_talk2car",
        use_slim=True
    )
    
    # Load model and dataset
    model, processor = load_model_and_processor(args.checkpoint_path, config)
    dataset = Talk2CarDataset(config, split=args.split, processor=processor)
    
    print(f"Loaded {len(dataset)} samples from {args.split} split")
    
    if args.mode in ['video', 'both']:
        print("\nCreating demo video frames...")
        create_demo_video_frames(model, processor, dataset, 
                               num_samples=args.num_samples)
    
    if args.mode in ['interactive', 'both']:
        print("\nStarting interactive demo...")
        interactive_demo(model, processor, dataset)

if __name__ == "__main__":
    main()
