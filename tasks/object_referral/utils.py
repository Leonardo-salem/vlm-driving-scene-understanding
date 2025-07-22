import re
import json
import torch
from typing import List, Dict, Optional

def extract_bbox_from_text(text: str) -> Optional[List[int]]:
    """Extract bbox from JSON format in model output"""
    # Try to extract JSON array
    json_match = re.search(r'\[\s*\{.*?"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\].*?\}\s*\]', text, re.DOTALL)
    if json_match:
        return [int(json_match.group(i)) for i in range(1, 5)]
    
    # Try to parse as JSON
    try:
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

def collate_fn(batch, processor):
    """Custom collate function for batching"""
    images = [item["image"] for item in batch]
    messages_list = [item["messages"] for item in batch]
    
    # Apply chat template
    texts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        for messages in messages_list
    ]
    
    # Process inputs
    model_inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    )
    
    # Create labels
    labels = model_inputs["input_ids"].clone()
    labels[:, :] = -100
    
    # Find and unmask only the JSON response
    for i, text in enumerate(texts):
        json_start_str = '[{"bbox_2d": ['
        json_start_pos = text.find(json_start_str)
        
        if json_start_pos > 0:
            json_end_pos = text.find('}]', json_start_pos) + 2
            json_str = text[json_start_pos:json_end_pos]
            json_tokens = processor.tokenizer(json_str, add_special_tokens=False)["input_ids"]
            
            # Find where these tokens appear
            for start_idx in range(len(model_inputs["input_ids"][i]) - len(json_tokens)):
                if torch.all(model_inputs["input_ids"][i, start_idx:start_idx+len(json_tokens)] == torch.tensor(json_tokens)):
                    labels[i, start_idx:start_idx+len(json_tokens)] = model_inputs["input_ids"][i, start_idx:start_idx+len(json_tokens)]
                    break
    
    model_inputs["labels"] = labels
    
    # Add metadata
    model_inputs["command_tokens"] = [item["command_token"] for item in batch]
    model_inputs["ground_truth_bboxes"] = torch.tensor([item["bbox"] for item in batch])
    
    return model_inputs
