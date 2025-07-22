from typing import Optional, List, Dict
from tasks.object_referral.config import Talk2CarConfig
import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional
from core.datasets.talk2car_minimal import get_talk2car_class
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
class Talk2CarDataset(Dataset):
    """Talk2Car dataset for object referral"""
    
    def __init__(
        self,
        config: Talk2CarConfig,
        split: str = "train",
        processor: Optional[AutoProcessor] = None
    ):
        self.config = config
        self.split = split
        self.processor = processor
        
        # Load Talk2Car dataset
        if config.use_slim:
            from core.datasets.talk2car_minimal import get_talk2car_class
            self.dataset = get_talk2car_class(
                root=config.talk2car_root,
                split=split,
                command_path='/home/ubuntu/vlm_autonomous_mobility/data_talk2car',

                slim=config.use_slim,
                verbose=False
            )
        else: # i porably donot need this since i'm using just the slim version
            # Full Talk2Car with nuScenes
            from core.datasets.talk2car_minimal import Talk2CarSlim as Talk2Car
            self.dataset = Talk2Car(
                root=config.nuscenes_root,
                split=split
            )
        
        self.commands = self.dataset.commands
        
    def __len__(self):
        return len(self.commands)
    
    def __getitem__(self, idx):
        sample = self.dataset.commands[idx]
        
        # Load image
        img_path = os.path.join(self.config.talk2car_root, "images", sample.t2c_image_name)
        
        if not os.path.exists(img_path):
            print(f"Warning: Image not found at {img_path}")
            return self.__getitem__((idx + 1) % len(self))
        
        print(f"Loading image from: {img_path}")
        print(f"Image exists: {os.path.exists(img_path)}")
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))
        
        # Get bounding box [x0, y0, w, h] and convert to [x1, y1, x2, y2]
        x0, y0, w, h = sample.get_2d_bbox()
        bbox = [x0, y0, x0 + w, y0 + h]
        
        # Create messages in Qwen2.5-VL format with JSON output
        messages = [
            {
                "role": "system",
                "content": "You are an AI assistant for autonomous vehicles. Given an image and a natural language command, identify the referred object by providing its bounding box coordinates in JSON format."
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Identify the object referenced by this command and provide its bounding box coordinates: \"{sample.command}\""}
                ]
            },
            {
                "role": "assistant",
                "content": f'[{{"bbox_2d": [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}], "label": "{sample.command}"}}]'
            }
        ]
        
        return {
            "image": image,
            "messages": messages,
            "bbox": bbox,
            "command_token": sample.command_token
        }
            
    
# Modified message format to be more explicit
    def _format_messages(self, command: str, x1: int, y1: int, x2: int, y2: int):
        """Format data as conversation for training"""
        messages = [
            {
                "role": "system",
                "content": "You are an AI assistant that helps identify objects in driving scenes. Always respond with exact bounding box coordinates in the format <box>x1,y1,x2,y2</box>."
            },
            {
                "role": "user", 
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Identify the object referenced by this command and provide its bounding box coordinates: \"{command}\""}
                ]
            },
            {
                "role": "assistant",
                "content": f"<box>{x1},{y1},{x2},{y2}</box>"
            }
        ]
        return messages

def collate_fn(batch, processor):
    """Custom collate function for batching"""
    images = [item["image"] for item in batch]
    messages_list = [item["messages"] for item in batch]
    
    # Apply chat template
    texts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        for messages in messages_list
    ]
    
    # Tokenize
    model_inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    )
    
    # Create labels - start with everything masked
    labels = model_inputs["input_ids"].clone()
    labels[:, :] = -100  # Mask everything first
    
    # Find and unmask ONLY the JSON response
    for i, text in enumerate(texts):
        # Find where JSON starts in the text
        json_start_str = '[{"bbox_2d": ['
        json_start_pos = text.find(json_start_str)
        
        if json_start_pos > 0:
            # Find end of JSON
            json_end_pos = text.find('}]', json_start_pos) + 2
            
            # Extract just the JSON string
            json_str = text[json_start_pos:json_end_pos]
            
            # Tokenize just the JSON to see how many tokens it is
            json_tokens = processor.tokenizer(json_str, add_special_tokens=False)["input_ids"]
            
            # Find where these exact tokens appear in the full tokenized sequence
            for start_idx in range(len(model_inputs["input_ids"][i]) - len(json_tokens)):
                # Check if we found the JSON tokens
                if torch.all(model_inputs["input_ids"][i, start_idx:start_idx+len(json_tokens)] == torch.tensor(json_tokens)):
                    # Found the JSON tokens! Unmask them in LABELS only
                    labels[i, start_idx:start_idx+len(json_tokens)] = model_inputs["input_ids"][i, start_idx:start_idx+len(json_tokens)]
                    print(f"Sample {i}: Training on tokens {start_idx} to {start_idx+len(json_tokens)} (JSON response)")
                    break
    
    model_inputs["labels"] = labels
    
    # Add metadata
    model_inputs["command_tokens"] = [item["command_token"] for item in batch]
    model_inputs["ground_truth_bboxes"] = torch.tensor([item["bbox"] for item in batch])
    
    return model_inputs

def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two boxes [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def extract_bbox_from_text(text):
    """Extract bbox from JSON format"""
    import json
    import re
    
    # Try to extract JSON array
    json_match = re.search(r'\[\s*\{.*?"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\].*?\}\s*\]', text, re.DOTALL)
    if json_match:
        return [int(json_match.group(i)) for i in range(1, 5)]
    
    # Try to parse as JSON
    try:
        # Find JSON content
        start = text.find('[')
        end = text.rfind(']') + 1
        if start >= 0 and end > start:
            json_str = text[start:end]
            data = json.loads(json_str)
            if isinstance(data, list) and len(data) > 0 and 'bbox_2d' in data[0]:
                return data[0]['bbox_2d']
    except:
        pass
    
    # Fallback: try simple number extraction
    numbers = re.findall(r'\d+', text)
    if len(numbers) >= 4:
        return [int(numbers[i]) for i in range(4)]
    
    return None
