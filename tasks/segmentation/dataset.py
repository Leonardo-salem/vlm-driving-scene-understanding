import json
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import cv2
from typing import Dict, List, Tuple, Optional

class Talk2CarRefSegDataset(Dataset):
    """Dataset for Talk2Car Referring Navigable Regions task."""
    
    def __init__(
        self,
        json_path: str,
        imgs_path: str,
        masks_path: str,
        split: str = 'train',
        image_size: Optional[Tuple[int, int]] = None,
        use_polygons: bool = False
    ):
        """
        Args:
            json_path: Path to talk2car JSON file
            imgs_path: Path to images directory
            masks_path: Path to masks directory
            split: 'train', 'val', or 'test'
            image_size: Optional image resize (width, height)
            use_polygons: If True, output polygons instead of bounding boxes
        """
        self.imgs_path = imgs_path
        self.masks_path = masks_path
        self.split = split
        self.image_size = image_size
        self.use_polygons = use_polygons
        
        # Load JSON data
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        self.data = data[split]
        self.ids = list(self.data.keys())
        
    def __len__(self):
        return len(self.ids)
    
    def mask_to_coordinates(self, mask: np.ndarray) -> Dict:
        """Convert binary mask to bounding box or polygon coordinates."""
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return None
        
        # Get the largest contour (main navigable region)
        largest_contour = max(contours, key=cv2.contourArea)
        
        if self.use_polygons:
            # Simplify polygon
            epsilon = 0.02 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            
            # Convert to normalized coordinates [0, 1000]
            h, w = mask.shape
            polygon = []
            for point in approx:
                x = int(point[0][0] * 1000 / w)
                y = int(point[0][1] * 1000 / h)
                polygon.append([x, y])
            
            return {'type': 'polygon', 'coords': polygon}
        else:
            # Get bounding box
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Normalize to [0, 1000] range
            height, width = mask.shape
            x1 = int(x * 1000 / width)
            y1 = int(y * 1000 / height)
            x2 = int((x + w) * 1000 / width)
            y2 = int((y + h) * 1000 / height)
            
            return {'type': 'box', 'coords': [[x1, y1, x2, y2]]}
    
    def format_output(self, coords: Dict) -> str:
        """Format coordinates as Qwen special tokens."""
        if coords is None:
            return "<ref>navigable region</ref><box>[[0,0,0,0]]</box>"
        
        if coords['type'] == 'box':
            x1, y1, x2, y2 = coords['coords'][0]
            return f"<ref>navigable region</ref><box>[[{x1},{y1},{x2},{y2}]]</box>"
        else:  # polygon
            points_str = ','.join([f"[{x},{y}]" for x, y in coords['coords']])
            return f"<ref>navigable region</ref><polygon>[{points_str}]</polygon>"
    
    def __getitem__(self, idx: int):
        sample_id = self.ids[idx]
        sample = self.data[sample_id]
        
        # Load image
        img_name = sample['img']
        img_path = os.path.join(self.imgs_path, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # Resize if specified
        if self.image_size:
            image = image.resize(self.image_size)
        
        # Get command
        command = sample['command']
        
        # For training/val, load mask and convert to coordinates
        if self.split != 'test' or os.path.exists(os.path.join(self.masks_path, f"gt_img_ann_{img_name.replace('img_', '').replace('.jpg', '.png')}")):
            # Load mask
            mask_name = f"gt_img_ann_{img_name.replace('img_', '').replace('.jpg', '.png')}"
            mask_path = os.path.join(self.masks_path, mask_name)
            
            if os.path.exists(mask_path):
                mask = Image.open(mask_path)
                if self.image_size:
                    mask = mask.resize(self.image_size)
                mask_array = np.array(mask)
                
                # Convert to binary mask
                if len(np.unique(mask_array)) > 2:
                    mask_array = (mask_array > 0).astype(np.uint8) * 255
                else:
                    mask_array = (mask_array > 0).astype(np.uint8) * 255
                
                # Get coordinates
                coords = self.mask_to_coordinates(mask_array)
                target = self.format_output(coords)
            else:
                target = None
                mask_array = None
        else:
            target = None
            mask_array = None
        
        return {
            'id': sample_id,
            'image': image,
            'command': command,
            'target': target,
            'mask': mask_array,
            'img_name': img_name
        }

class Talk2CarCollator:
    """Custom collator for Talk2Car dataset with Qwen processor."""
    
    def __init__(self, processor, max_length=2048):
        self.processor = processor
        self.max_length = max_length
    
    def create_conversation(self, command: str, target: Optional[str] = None) -> List[Dict]:
        """Create conversation format for Qwen."""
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
        
        if target is not None:
            messages.append({
                "role": "assistant",
                "content": target
            })
        
        return messages
    
    def __call__(self, batch):
        # Separate components
        images = [item['image'] for item in batch]
        commands = [item['command'] for item in batch]
        targets = [item['target'] for item in batch]
        
        # Create conversations
        texts = []
        for i, (command, target) in enumerate(zip(commands, targets)):
            conversation = self.create_conversation(command, target)
            
            # Apply chat template
            text = self.processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=False if target else True
            )
            texts.append(text)
        
        # Process with Qwen processor
        inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # For training, create labels with proper masking
        if targets[0] is not None:
            labels = inputs["input_ids"].clone()
            
            # Mask everything except assistant responses
            for i, text in enumerate(texts):
                # Find where assistant response starts
                assistant_start = text.rfind("<|im_start|>assistant")
                if assistant_start != -1:
                    # Tokenize up to assistant start
                    prefix = text[:assistant_start]
                    prefix_tokens = self.processor.tokenizer(
                        prefix,
                        add_special_tokens=False,
                        return_tensors="pt"
                    )["input_ids"]
                    
                    # Mask these tokens in labels
                    prefix_len = prefix_tokens.shape[1]
                    labels[i, :prefix_len] = -100
                else:
                    # No assistant response, mask everything
                    labels[i, :] = -100
            
            inputs["labels"] = labels
        
        # Add metadata
        inputs["ids"] = [item['id'] for item in batch]
        inputs["img_names"] = [item['img_name'] for item in batch]
        
        return inputs