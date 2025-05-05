"""
Data transformations for object referring datasets.
"""
import torch
import torchvision.transforms as T
from typing import Dict, Tuple, Optional, List, Union, Any


def get_transform(split: str, 
                 image_size: Tuple[int, int] = (224, 224),
                 mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                 std: Tuple[float, float, float] = (0.229, 0.224, 0.225)) -> T.Compose:
    """
    Get image transformations for different dataset splits.
    
    Args:
        split: Dataset split, one of ['train', 'val', 'test'].
        image_size: Target image size (height, width).
        mean: Mean values for normalization.
        std: Standard deviation values for normalization.
        
    Returns:
        Composition of image transformations.
    """
    normalize = T.Normalize(mean=mean, std=std)
    
    if split == 'train':
        return T.Compose([
            T.Resize(image_size),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            T.ToTensor(),
            normalize,
        ])
    else:
        return T.Compose([
            T.Resize(image_size),
            T.ToTensor(),
            normalize,
        ])


def normalize_bbox(bbox: torch.Tensor, 
                  image_width: int, 
                  image_height: int) -> torch.Tensor:
    """
    Normalize bounding box coordinates to [0, 1] range.
    
    Args:
        bbox: Bounding box coordinates [x1, y1, x2, y2] or [x, y, w, h].
        image_width: Original image width.
        image_height: Original image height.
        
    Returns:
        Normalized bounding box coordinates.
    """
    # Check if bbox is in [x1, y1, x2, y2] format
    if bbox.shape[-1] == 4:
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:  # [x1, y1, x2, y2] format
            normalized_bbox = torch.zeros_like(bbox, dtype=torch.float32)
            normalized_bbox[0] = bbox[0] / image_width
            normalized_bbox[1] = bbox[1] / image_height
            normalized_bbox[2] = bbox[2] / image_width
            normalized_bbox[3] = bbox[3] / image_height
            return normalized_bbox
        else:  # [x, y, w, h] format
            normalized_bbox = torch.zeros_like(bbox, dtype=torch.float32)
            normalized_bbox[0] = bbox[0] / image_width
            normalized_bbox[1] = bbox[1] / image_height
            normalized_bbox[2] = bbox[2] / image_width
            normalized_bbox[3] = bbox[3] / image_height
            return normalized_bbox
    else:
        raise ValueError(f"Bounding box should have 4 elements, got {bbox.shape[-1]}")


def convert_bbox_format(bbox: torch.Tensor, 
                       source_format: str, 
                       target_format: str) -> torch.Tensor:
    """
    Convert between different bounding box formats.
    
    Args:
        bbox: Bounding box coordinates.
        source_format: Source format, one of ['xyxy', 'xywh', 'cxcywh'].
        target_format: Target format, one of ['xyxy', 'xywh', 'cxcywh'].
        
    Returns:
        Converted bounding box coordinates.
    """
    if source_format == target_format:
        return bbox
    
    converted_bbox = torch.zeros_like(bbox)
    
    # Convert to [x1, y1, x2, y2] format
    if source_format == 'xywh':
        x1 = bbox[..., 0]
        y1 = bbox[..., 1]
        x2 = bbox[..., 0] + bbox[..., 2]
        y2 = bbox[..., 1] + bbox[..., 3]
    elif source_format == 'cxcywh':
        x1 = bbox[..., 0] - bbox[..., 2] / 2
        y1 = bbox[..., 1] - bbox[..., 3] / 2
        x2 = bbox[..., 0] + bbox[..., 2] / 2
        y2 = bbox[..., 1] + bbox[..., 3] / 2
    elif source_format == 'xyxy':
        x1 = bbox[..., 0]
        y1 = bbox[..., 1]
        x2 = bbox[..., 2]
        y2 = bbox[..., 3]
    else:
        raise ValueError(f"Unsupported source format: {source_format}")
    
    # Convert from [x1, y1, x2, y2] format to target format
    if target_format == 'xywh':
        converted_bbox[..., 0] = x1
        converted_bbox[..., 1] = y1
        converted_bbox[..., 2] = x2 - x1
        converted_bbox[..., 3] = y2 - y1
    elif target_format == 'cxcywh':
        converted_bbox[..., 0] = (x1 + x2) / 2
        converted_bbox[..., 1] = (y1 + y2) / 2
        converted_bbox[..., 2] = x2 - x1
        converted_bbox[..., 3] = y2 - y1
    elif target_format == 'xyxy':
        converted_bbox[..., 0] = x1
        converted_bbox[..., 1] = y1
        converted_bbox[..., 2] = x2
        converted_bbox[..., 3] = y2
    else:
        raise ValueError(f"Unsupported target format: {target_format}")
    
    return converted_bbox


def bboxes_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, format: str = 'xyxy') -> torch.Tensor:
    """
    Calculate Intersection over Union (IoU) between two sets of bounding boxes.
    
    Args:
        boxes1: First set of bounding boxes.
        boxes2: Second set of bounding boxes.
        format: Bounding box format, one of ['xyxy', 'xywh', 'cxcywh'].
        
    Returns:
        IoU values.
    """
    # Convert to [x1, y1, x2, y2] format
    if format != 'xyxy':
        boxes1 = convert_bbox_format(boxes1, format, 'xyxy')
        boxes2 = convert_bbox_format(boxes2, format, 'xyxy')
    
    # Calculate intersection
    x1 = torch.max(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.min(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.min(boxes1[..., 3], boxes2[..., 3])
    
    # Calculate area of intersection
    width = torch.clamp(x2 - x1, min=0)
    height = torch.clamp(y2 - y1, min=0)
    intersection = width * height
    
    # Calculate area of both boxes
    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
    
    # Calculate IoU
    union = area1 + area2 - intersection
    iou = intersection / union
    
    return iou