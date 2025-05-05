import os
import time
import yaml
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional, Union, Any
import logging

# Import custom modules
# Make sure to update these imports according to your project structure
from src.data.talk2car_dataset import build_talk2car_dataloader
from src.models.owlvit import OwlVITObjectReferring
from src.utils.logger import setup_logger


def setup_logger(log_dir: str, name: str) -> logging.Logger:
    """
    Setup logger.
    
    Args:
        log_dir: Directory to save logs.
        name: Logger name.
        
    Returns:
        Logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Create file handler
    file_handler = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


class ObjectReferringTrainer:
    """
    Trainer class for object referring task with PEFT LoRA.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration.
        """
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
        
        # Setup logger
        self.logger = setup_logger(config['log_dir'], 'train')
        self.logger.info(f"Using device: {self.device}")
        
        # Setup tensorboard
        self.tb_writer = SummaryWriter(log_dir=config['log_dir'])
        
        # Build dataloaders
        self.train_loader = self._build_dataloader('train')
        self.val_loader = self._build_dataloader('val')
        
        # Build model
        self.model = self._build_model()
        
        # Setup optimizer and scheduler
        self.optimizer, self.scheduler = self._build_optimizer()
        
        # Setup criterion
        self.criterion = self._build_criterion()
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_metric = 0.0
        
        # Load checkpoint if specified
        if config.get('resume_from', None):
            self._load_checkpoint(config['resume_from'])
    
    def _build_dataloader(self, split: str) -> DataLoader:
        """
        Build dataloader for a specific split.
        
        Args:
            split: Dataset split ('train' or 'val').
            
        Returns:
            DataLoader for the specified split.
        """
        data_config = self.config['data']
        
        dataloader = build_talk2car_dataloader(
            data_dir=data_config['data_dir'],
            split=split,
            batch_size=data_config['batch_size'] if split == 'train' else data_config.get('val_batch_size', 32),
            num_workers=data_config.get('num_workers', 4),
            slim_version=data_config.get('slim_version', True),
            max_samples=data_config.get('max_samples', None)
        )
        
        return dataloader
    
    def _build_model(self) -> nn.Module:
        """
        Build model with PEFT LoRA.
        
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
    
    def _build_optimizer(self) -> Tuple[optim.Optimizer, Optional[optim.lr_scheduler._LRScheduler]]:
        """
        Build optimizer and scheduler.
        
        Returns:
            Tuple of (optimizer, scheduler).
        """
        optim_config = self.config['optimization']
        
        # Filter parameters to optimize (only trainable ones)
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        
        # Create optimizer
        if optim_config['optimizer'] == 'adam':
            optimizer = optim.Adam(
                parameters,
                lr=optim_config['learning_rate'],
                weight_decay=optim_config.get('weight_decay', 0)
            )
        elif optim_config['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                parameters,
                lr=optim_config['learning_rate'],
                weight_decay=optim_config.get('weight_decay', 1e-4)
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optim_config['optimizer']}")
        
        # Create scheduler
        if optim_config.get('scheduler', None) == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=optim_config.get('epochs', 100),
                eta_min=optim_config.get('min_lr', 1e-6)
            )
        elif optim_config.get('scheduler', None) == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=optim_config.get('step_size', 30),
                gamma=optim_config.get('gamma', 0.1)
            )
        elif optim_config.get('scheduler', None) is None:
            scheduler = None
        else:
            raise ValueError(f"Unsupported scheduler: {optim_config['scheduler']}")
        
        return optimizer, scheduler
    
    def _build_criterion(self) -> nn.Module:
        """
        Build loss criterion.
        
        Returns:
            Loss criterion.
        """
        loss_config = self.config.get('loss', {})
        loss_type = loss_config.get('type', 'giou')
        
        if loss_type == 'giou':
            # Generalized IoU loss
            class GeneralizedIoULoss(nn.Module):
                def __init__(self):
                    super().__init__()
                
                def forward(self, pred_boxes, target_boxes):
                    return 1 - box_giou(pred_boxes, target_boxes).mean()
            
            return GeneralizedIoULoss()
        elif loss_type == 'l1':
            # L1 loss
            return nn.L1Loss()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint.
        """
        self.logger.info(f"Loading checkpoint from {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # For PEFT models, we need to handle loading differently
        if self.config['model'].get('use_lora', True):
            # Load PEFT model
            self.model = OwlVITObjectReferring.from_pretrained(
                checkpoint_path,
                model_name=self.config['model']['model_name'],
                use_lora=True,
                lora_rank=self.config['model'].get('lora_rank', 8),
                lora_alpha=self.config['model'].get('lora_alpha', 16),
                lora_dropout=self.config['model'].get('lora_dropout', 0.1),
                freeze_vision_encoder=self.config['model'].get('freeze_vision_encoder', True),
            )
            self.model = self.model.to(self.device)
            
            # Recreate optimizer and scheduler
            self.optimizer, self.scheduler = self._build_optimizer()
        else:
            # Load model weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            # Load optimizer state
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Load scheduler state if it exists
            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load training state
        if 'epoch' in checkpoint:
            self.epoch = checkpoint['epoch']
        if 'global_step' in checkpoint:
            self.global_step = checkpoint['global_step']
        if 'best_val_metric' in checkpoint:
            self.best_val_metric = checkpoint['best_val_metric']
        
        self.logger.info(f"Loaded checkpoint at epoch {self.epoch}")
    
    def _save_checkpoint(self, is_best: bool = False) -> None:
        """
        Save checkpoint.
        
        Args:
            is_best: Whether this is the best checkpoint so far.
        """
        checkpoint_dir = os.path.join(self.config['log_dir'], 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # For PEFT models, save using the PEFT save_pretrained method
        if self.config['model'].get('use_lora', True):
            # Save latest checkpoint
            latest_path = os.path.join(checkpoint_dir, 'latest')
            self.model.save_pretrained(latest_path)
            
            # Save checkpoint for current epoch
            epoch_path = os.path.join(checkpoint_dir, f'epoch_{self.epoch:03d}')
            self.model.save_pretrained(epoch_path)
            
            # Save best checkpoint if needed
            if is_best:
                best_path = os.path.join(checkpoint_dir, 'best')
                self.model.save_pretrained(best_path)
                self.logger.info(f"Saved best checkpoint at epoch {self.epoch}")
            
            # Save training state
            training_state = {
                'epoch': self.epoch,
                'global_step': self.global_step,
                'best_val_metric': self.best_val_metric
            }
            
            torch.save(training_state, os.path.join(checkpoint_dir, 'training_state.pt'))
        else:
            # Create checkpoint
            checkpoint = {
                'epoch': self.epoch,
                'global_step': self.global_step,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_val_metric': self.best_val_metric
            }
            
            # Add scheduler state if it exists
            if self.scheduler is not None:
                checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            
            # Save latest checkpoint
            latest_path = os.path.join(checkpoint_dir, 'latest.pth')
            torch.save(checkpoint, latest_path)
            
            # Save checkpoint for current epoch
            epoch_path = os.path.join(checkpoint_dir, f'epoch_{self.epoch:03d}.pth')
            torch.save(checkpoint, epoch_path)
            
            # Save best checkpoint if needed
            if is_best:
                best_path = os.path.join(checkpoint_dir, 'best.pth')
                torch.save(checkpoint, best_path)
                self.logger.info(f"Saved best checkpoint at epoch {self.epoch}")
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics.
        """
        self.model.train()
        epoch_loss = 0.0
        epoch_giou = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for batch in pbar:
            # Move batch to device
            images = batch['image'].to(self.device)
            target_boxes = batch['target_box'].to(self.device)
            commands = batch['command']
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images, commands)
            pred_boxes = outputs['pred_boxes']
            
            # Compute loss
            loss = self.criterion(pred_boxes, target_boxes)
            
            # Backward pass
            loss.backward()
            
            # Update weights
            self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            
            # Compute IoU for monitoring
            with torch.no_grad():
                giou = box_giou(pred_boxes, target_boxes).mean().item()
                epoch_giou += giou
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'giou': giou
            })
            
            # Update global step
            self.global_step += 1
            
            # Log to tensorboard
            self.tb_writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.tb_writer.add_scalar('train/giou', giou, self.global_step)
        
        # Compute epoch metrics
        num_batches = len(self.train_loader)
        epoch_loss /= num_batches
        epoch_giou /= num_batches
        
        # Log epoch metrics
        self.logger.info(f"Train Epoch {self.epoch}: loss={epoch_loss:.4f}, giou={epoch_giou:.4f}")
        
        return {
            'loss': epoch_loss,
            'giou': epoch_giou
        }
    
    def validate(self) -> Dict[str, float]:
        """
        Validate model.
        
        Returns:
            Dictionary of validation metrics.
        """
        self.model.eval()
        val_loss = 0.0
        val_giou = 0.0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for batch in pbar:
                # Move batch to device
                images = batch['image'].to(self.device)
                target_boxes = batch['target_box'].to(self.device)
                commands = batch['command']
                
                # Forward pass
                outputs = self.model(images, commands)
                pred_boxes = outputs['pred_boxes']
                
                # Compute loss
                loss = self.criterion(pred_boxes, target_boxes)
                
                # Update metrics
                val_loss += loss.item()
                giou = box_giou(pred_boxes, target_boxes).mean().item()
                val_giou += giou
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': loss.item(),
                    'giou': giou
                })
        
        # Compute validation metrics
        num_batches = len(self.val_loader)
        val_loss /= num_batches
        val_giou /= num_batches
        
        # Log validation metrics
        self.logger.info(f"Validation Epoch {self.epoch}: loss={val_loss:.4f}, giou={val_giou:.4f}")
        
        # Log to tensorboard
        self.tb_writer.add_scalar('val/loss', val_loss, self.epoch)
        self.tb_writer.add_scalar('val/giou', val_giou, self.epoch)
        
        return {
            'loss': val_loss,
            'giou': val_giou
        }
    
    def train(self) -> None:
        """
        Train model for specified number of epochs.
        """
        num_epochs = self.config['optimization']['epochs']
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler if it exists
            if self.scheduler is not None:
                self.scheduler.step()
                lr = self.scheduler.get_last_lr()[0]
                self.tb_writer.add_scalar('train/lr', lr, self.epoch)
            
            # Check if this is the best model so far
            val_metric = val_metrics['giou']  # Use GIoU as the main metric
            is_best = val_metric > self.best_val_metric
            
            if is_best:
                self.best_val_metric = val_metric
            
            # Save checkpoint
            self._save_checkpoint(is_best=is_best)
            
            # Log epoch summary
            self.logger.info(
                f"Epoch {self.epoch} summary: "
                f"train_loss={train_metrics['loss']:.4f}, "
                f"train_giou={train_metrics['giou']:.4f}, "
                f"val_loss={val_metrics['loss']:.4f}, "
                f"val_giou={val_metrics['giou']:.4f}, "
                f"best_val_giou={self.best_val_metric:.4f}"
            )
        
        self.logger.info("Training completed!")


# Utility functions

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
    parser = argparse.ArgumentParser(description='Train object referring model with PEFT LoRA')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create trainer
    trainer = ObjectReferringTrainer(config)
    
    # Train model
    trainer.train()


if __name__ == '__main__':
    main()