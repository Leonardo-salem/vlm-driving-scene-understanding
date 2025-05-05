#!/usr/bin/env python
"""
Main training script for fine-tuning OWL-ViT with LoRA on Talk2Car dataset.
"""
import os
import argparse
import yaml
import torch
from datetime import datetime

# Import from project modules
from src.data.talk2car_dataset import build_talk2car_dataloader
from src.models.owlvit import OwlVITObjectReferring
from src.training.trainer import ObjectReferringTrainer

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train OWL-ViT with LoRA for object referring')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--data_dir', type=str, help='Path to data directory (overrides config)')
    parser.add_argument('--output_dir', type=str, help='Path to output directory (overrides config)')
    parser.add_argument('--batch_size', type=int, help='Batch size (overrides config)')
    parser.add_argument('--lr', type=float, help='Learning rate (overrides config)')
    parser.add_argument('--epochs', type=int, help='Number of epochs (overrides config)')
    parser.add_argument('--resume_from', type=str, help='Resume training from checkpoint')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    return parser.parse_args()

def main():
    """Main function."""
    # Parse arguments
    args = parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command line arguments
    if args.data_dir:
        config['data']['data_dir'] = args.data_dir
    if args.output_dir:
        config['log_dir'] = args.output_dir
    if args.batch_size:
        config['data']['batch_size'] = args.batch_size
    if args.lr:
        config['optimization']['learning_rate'] = args.lr
    if args.epochs:
        config['optimization']['epochs'] = args.epochs
    if args.resume_from:
        config['resume_from'] = args.resume_from
    
    # Create output directory with timestamp
    if 'log_dir' not in config:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config['log_dir'] = os.path.join('logs', f'talk2car_owlvit_lora_{timestamp}')
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Save config
    config_path = os.path.join(config['log_dir'], 'config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    # Create trainer
    trainer = ObjectReferringTrainer(config)
    
    # Start training
    trainer.train()

if __name__ == '__main__':
    main()