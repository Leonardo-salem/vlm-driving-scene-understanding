#!/usr/bin/env python3
"""Full test set inference with fixed generation parameters"""

import json
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
import re
import os
from tqdm import tqdm
import time

def extract_bbox_from_text(text):
    """Extract bounding box from model output text with better error handling"""
    # Clean the text first - remove repetitive patterns
    cleaned_text = re.sub(r'(\}\]\})+.*$', '}]}', text)
    
    # Try to find JSON-like bbox
    json_match = re.search(r'\[\s*\{.*?"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\].*?\}\s*\]', cleaned_text, re.DOTALL)
    if json_match:
        return [int(json_match.group(i)) for i in range(1, 5)]
    
    # Try simple array format
    array_match = re.search(r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', text)
    if array_match:
        return [int(array_match.group(i)) for i in range(1, 5)]
    
    return None

def run_full_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print("Loading model...")
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(model, "/home/ubuntu/vlm-autonomous-mobility/outputs/models/qwen25vl-talk2car-optimized/checkpoint-2200")
    model.eval()

    # Load test commands
    print("Loading test commands...")
    with open('/home/ubuntu/vlm_autonomous_mobility/data/commands/test_commands.json', 'r') as f:
        test_data = json.load(f)

    predictions = {}
    successful_extractions = 0
    failed_images = []
    
    print(f"Running inference on {len(test_data['commands'])} test samples...")
    start_time = time.time()
    
    for i, sample in enumerate(tqdm(test_data['commands'], desc="Processing")):
        # Get image
        img_name = sample['t2c_img']
        img_path = f'/home/ubuntu/vlm_autonomous_mobility/data/images/{img_name}'
        
        if not os.path.exists(img_path):
            failed_images.append(img_name)
            continue
            
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            failed_images.append(img_name)
            continue
        
        command = sample['command']
        cmd_token = sample['command_token']
        
        # Prepare messages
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
        
        # Process input
        inputs = processor(
            text=processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            images=image,
            return_tensors="pt"
        ).to(device)
        
        # Generate with FIXED parameters
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                repetition_penalty=1.1 
            )
        
        # Decode response
        generated_text = processor.decode(outputs[0], skip_special_tokens=True)
        
        # Extract assistant response
        assistant_start = generated_text.rfind("assistant\n")
        if assistant_start != -1:
            model_output = generated_text[assistant_start + len("assistant\n"):].strip()
        else:
            model_output = generated_text.strip()
        
        # Extract bbox
        pred_bbox = extract_bbox_from_text(model_output)
        
        if pred_bbox:
            # Convert to [x, y, width, height] format required by Talk2Car
            x1, y1, x2, y2 = pred_bbox
            bbox_xywh = [x1, y1, x2-x1, y2-y1]
            successful_extractions += 1
        else:
            # Improved fallback: use image-specific center
            img_w, img_h = image.size
            bbox_xywh = [img_w//2 - 50, img_h//2 - 50, 100, 100]
        
        predictions[cmd_token] = bbox_xywh
        
        # Save progress every 100 samples
        if (i + 1) % 100 == 0:
            with open('talk2car_test_predictions_optimized_progress.json', 'w') as f:
                json.dump(predictions, f, indent=2)
    
    # Final save
    with open('talk2car_test_predictions_optimized_cp2200.json', 'w') as f:
        json.dump(predictions, f, indent=2)
    
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n" + "="*60)
    print("INFERENCE COMPLETE!")
    print("="*60)
    print(f"Total samples processed: {len(predictions)}")
    print(f"Successful extractions: {successful_extractions}")
    print(f"Success rate: {successful_extractions/len(predictions)*100:.2f}%")
    print(f"Failed images: {len(failed_images)}")
    print(f"Duration: {duration/3600:.1f} hours")
    print(f"Predictions saved to: talk2car_test_predictions.json")
    
    if failed_images:
        print(f"Failed images: {failed_images[:5]}..." if len(failed_images) > 5 else failed_images)
    
    return predictions

if __name__ == "__main__":
    run_full_inference()