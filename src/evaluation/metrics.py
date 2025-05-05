import os
import yaml
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional, Union, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# Import custom modules
# Make sure to update these imports according to your project structure
from src.data.talk2car_dataset import build_talk2car_dataloader
from src.models.owlvit import OwlVITObjectReferring
from src.utils.logger import setup_logger


class ObjectReferringEvaluator:
    """
    Evaluator class for object referring task.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize evaluator.
        
        Args:
            config: Evaluation configuration.
        """
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
        
        # Setup logger
        self.logger = setup_logger(config['log_dir'], 'evaluate')
        self.logger.info(f"Using device: {self.device}")
        
        # Build dataloader
        self.dataloader = self._build_dataloader()
        
        # Build model
        self.model = self._build_model()
        
        # Load checkpoint
        self._load_checkpoint(config['checkpoint_path'])
        
        # Set IoU thresholds for evaluation
        self.iou_thresholds = config.get('iou_thresholds', [0.5, 0.75, 0.9])
    
    def _build_dataloader(self) -> DataLoader:
        """
        Build dataloader for evaluation.
        
        Returns:
            DataLoader for evaluation.
        """
        data_config = self.config['data']
        
        dataloader = build_talk2car_dataloader(
            data_dir=data_config['data_dir'],
            split=data_config.get('split', 'test'),
            batch_size=data_config.get('batch_size', 32),
            num_workers=data_config.get('num_workers', 4),
            slim_version=data_config.get('slim_version', True),
            max_samples=data_config.get('max_samples', None)
        )
        
        return dataloader
    
    def _build_model(self) -> nn.Module:
        """
        Build model.
        
        Returns:
            Model instance.
        """
        model_config = self.config['model']
        
        model = OwlVITObjectReferring(
            model_name=model_config['model_name'],
            use_lora=model_config.get('use_lora', True),
            lora_rank=model_config.get('lora_rank', 8),
            lora_alpha=model_config.get('lora_alpha', 16),
            lora_dropout=model_config.get('lora_dropout', 0.1),
            freeze_vision_encoder=model_config.get('freeze_vision_encoder', True),
            num_query_tokens=model_config.get('num_query_tokens', 16)
        )
        
        # Move model to device
        model = model.to(self.device)
        
        return model
    
    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint.
        """
        self.logger.info(f"Loading checkpoint from {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate model.
        
        Returns:
            Dictionary of evaluation metrics.
        """
        self.model.eval()
        
        # Initialize metrics
        metrics = {
            'accuracy': 0.0,
            'giou': 0.0
        }
        
        # Initialize IoU metrics for different thresholds
        for threshold in self.iou_thresholds:
            metrics[f'accuracy@{threshold}'] = 0.0
        
        with torch.no_grad():
            pbar = tqdm(self.dataloader, desc="Evaluation")
            
            for batch in pbar:
                # Move batch to device
                images = batch['image'].to(self.device)
                target_boxes = batch['target_box'].to(self.device)
                commands = batch['command']
                
                # Forward pass
                outputs = self.model(images, commands)
                pred_boxes = outputs['pred_boxes']
                
                # Compute metrics
                batch_size = images.shape[0]
                
                # Compute IoU
                ious = box_iou(pred_boxes, target_boxes)
                
                # Compute GIoU for overall metric
                gious = box_giou(pred_boxes, target_boxes)
                metrics['giou'] += gious.mean().item() * batch_size
                
                # Compute accuracy for different IoU thresholds
                for threshold in self.iou_thresholds:
                    accuracy = (ious > threshold).float().mean().item()
                    metrics[f'accuracy@{threshold}'] += accuracy * batch_size
                
                # Update progress bar
                pbar.set_postfix({
                    'giou': gious.mean().item(),
                    'acc@0.5': (ious > 0.5).float().mean().item()
                })
        
        # Normalize metrics by number of samples
        num_samples = len(self.dataloader.dataset)
        
        for key in metrics:
            metrics[key] /= num_samples
        
        # Log metrics
        self.logger.info("Evaluation results:")
        for key, value in metrics.items():
            self.logger.info(f"  {key}: {value:.4f}")
        
        return metrics
    
    def visualize(self, num_samples: int = 10, output_dir: str = None) -> None:
        """
        Visualize model predictions.
        
        Args:
            num_samples: Number of samples to visualize.
            output_dir: Directory to save visualizations.
        """
        if output_dir is None:
            output_dir = os.path.join(self.config['log_dir'], 'visualizations')
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.model.eval()
        
        with torch.no_grad():
            # Get a batch of data
            for i, batch in enumerate(self.dataloader):
                if i >= (num_samples + 31) // 32:  # Ceiling division
                    break
                
                # Move batch to device
                images = batch['image'].to(self.device)
                target_boxes = batch['target_box'].to(self.device)
                commands = batch['command']
                sample_ids = batch['sample_id']
                
                # Forward pass
                outputs = self.model(images, commands)
                pred_boxes = outputs['pred_boxes']
                
                # Convert tensors to numpy arrays
                images_np = images.cpu().numpy()
                target_boxes_np = target_boxes.cpu().numpy()
                pred_boxes_np = pred_boxes.cpu().numpy()
                
                # Denormalize images
                mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
                std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
                images_np = images_np * std + mean
                images_np = np.clip(images_np, 0, 1)
                
                # Visualize each sample in the batch
                for j in range(min(len(images), num_samples - i * 32)):
                    # Create figure
                    fig, ax = plt.subplots(1, figsize=(10, 10))
                    
                    # Display image
                    image = images_np[j].transpose(1, 2, 0)
                    ax.imshow(image)
                    
                    # Draw ground truth box
                    x, y, w, h = target_boxes_np[j]
                    x1, y1 = x - w/2, y - h/2
                    rect = patches.Rectangle((x1 * 224, y1 * 224), w * 224, h * 224, 
                                           linewidth=2, edgecolor='g', facecolor='none')
                    ax.add_patch(rect)
                    
                    # Draw predicted box
                    x, y, w, h = pred_boxes_np[j]
                    x1, y1 = x - w/2, y - h/2
                    rect = patches.Rectangle((x1 * 224, y1 * 224), w * 224, h * 224, 
                                           linewidth=2, edgecolor='r', facecolor='none')
                    ax.add_patch(rect)
                    
                    # Add command as title
                    ax.set_title(commands[j][:50])
                    
                    # Remove axes
                    ax.axis('off')
                    
                    # Save figure
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'{sample_ids[j]}.png'))
                    plt.close()
        
        self.logger.info(f"Saved {num_samples} visualizations to {output_dir}")


# Utility functions

def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of bounding boxes.
    
    Args:
        boxes1: First set of boxes [N, 4] in format [x_center, y_center, width, height].
        boxes2: Second set of boxes [N, 4] in format [x_center, y_center, width, height].
        
    Returns:
        IoU [N].
    """
    # Convert boxes from [x_center, y_center, width, height] to [x1, y1, x2, y2]
    boxes1_xyxy = torch.zeros_like(boxes1)
    boxes2_xyxy = torch.zeros_like(boxes2)
    
    boxes1_xyxy[..., 0] = boxes1[..., 0] - boxes1[..., 2] / 2
    boxes1_xyxy[..., 1] = boxes1[..., 1] - boxes1[..., 3] / 2
    boxes1_xyxy[..., 2] = boxes1[..., 0] + boxes1[..., 2] / 2
    boxes1_xyxy[..., 3] = boxes1[..., 1] + boxes1[..., 3] / 2
    
    boxes2_xyxy[..., 0] = boxes2[..., 0] - boxes2[..., 2] / 2
    boxes2_xyxy[..., 1] = boxes2[..., 1] - boxes2[..., 3] / 2
    boxes2_xyxy[..., 2] = boxes2[..., 0] + boxes2[..., 2] / 2
    boxes2_xyxy[..., 3] = boxes2[..., 1] + boxes2[..., 3] / 2
    
    # Get area of boxes
    area1 = (boxes1_xyxy[..., 2] - boxes1_xyxy[..., 0]) * (boxes1_xyxy[..., 3] - boxes1_xyxy[..., 1])
    area2 = (boxes2_xyxy[..., 2] - boxes2_xyxy[..., 0]) * (boxes2_xyxy[..., 3] - boxes2_xyxy[..., 1])
    
    # Get intersection area
    top_left = torch.max(boxes1_xyxy[..., :2], boxes2_xyxy[..., :2])
    bottom_right = torch.min(boxes1_xyxy[..., 2:], boxes2_xyxy[..., 2:])
    size = torch.clamp(bottom_right - top_left, min=0)
    inter = size[..., 0] * size[..., 1]
    
    # Get union area
    union = area1 + area2 - inter
    
    # Get IoU
    iou = inter / union
    
    return iou


def box_giou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute generalized IoU between two sets of bounding boxes.
    
    Args:
        boxes1: First set of boxes [N, 4] in format [x_center, y_center, width, height].
        boxes2: Second set of boxes [N, 4] in format [x_center, y_center, width, height].
        
    Returns:
        Generalized IoU [N].
    """
    # Convert boxes from [x_center, y_center, width, height] to [x1, y1, x2, y2]
    boxes1_xyxy = torch.zeros_like(boxes1)
    boxes2_xyxy = torch.zeros_like(boxes2)
    
    boxes1_xyxy[..., 0] = boxes1[..., 0] - boxes1[..., 2] / 2
    boxes1_xyxy[..., 1] = boxes1[..., 1] - boxes1[..., 3] / 2
    boxes1_xyxy[..., 2] = boxes1[..., 0] + boxes1[..., 2] / 2
    boxes1_xyxy[..., 3] = boxes1[..., 1] + boxes1[..., 3] / 2
    
    boxes2_xyxy[..., 0] = boxes2[..., 0] - boxes2[..., 2] / 2
    boxes2_xyxy[..., 1] = boxes2[..., 1] - boxes2[..., 3] / 2
    boxes2_xyxy[..., 2] = boxes2[..., 0] + boxes2[..., 2] / 2
    boxes2_xyxy[..., 3] = boxes2[..., 1] + boxes2[..., 3] / 2
    
    # Get area of boxes
    area1 = (boxes1_xyxy[..., 2] - boxes1_xyxy[..., 0]) * (boxes1_xyxy[..., 3] - boxes1_xyxy[..., 1])
    area2 = (boxes2_xyxy[..., 2] - boxes2_xyxy[..., 0]) * (boxes2_xyxy[..., 3] - boxes2_xyxy[..., 1])
    
    # Get intersection area
    top_left = torch.max(boxes1_xyxy[..., :2], boxes2_xyxy[..., :2])
    bottom_right = torch.min(boxes1_xyxy[..., 2:], boxes2_xyxy[..., 2:])
    size = torch.clamp(bottom_right - top_left, min=0)
    inter = size[..., 0] * size[..., 1]
    
    # Get union area
    union = area1 + area2 - inter
    
    # Get IoU
    iou = inter / union
    
    # Get convex hull area
    convex_top_left = torch.min(boxes1_xyxy[..., :2], boxes2_xyxy[..., :2])
    convex_bottom_right = torch.max(boxes1_xyxy[..., 2:], boxes2_xyxy[..., 2:])
    convex_size = torch.clamp(convex_bottom_right - convex_top_left, min=0)
    convex_area = convex_size[..., 0] * convex_size[..., 1]
    
    # Get GIoU
    giou = iou - (convex_area - union) / convex_area
    
    return giou


# Main function

def main():
    """Main function."""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Evaluate object referring model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--visualize', action='store_true', help='Visualize predictions')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to visualize')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create evaluator
    evaluator = ObjectReferringEvaluator(config)
    
    # Evaluate model
    metrics = evaluator.evaluate()
    
    # Visualize predictions if specified
    if args.visualize:
        evaluator.visualize(num_samples=args.num_samples)


if __name__ == '__main__':
    main()