import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Dict, List, Tuple, Optional, Union


class Talk2CarDataset(Dataset):
    """
    Dataset class for Talk2Car dataset.
    Talk2Car is a dataset for object referring in autonomous driving,
    built on top of the nuScenes dataset.
    """
    
    def __init__(self, 
                 data_dir: str,
                 split: str = 'train',
                 transform: Optional[transforms.Compose] = None,
                 slim_version: bool = True,
                 max_samples: Optional[int] = None):
        """
        Initialize the Talk2Car dataset.
        
        Args:
            data_dir: Path to the Talk2Car dataset.
            split: Dataset split, one of ['train', 'val', 'test'].
            transform: Image transformations.
            slim_version: Whether to use the slim version of Talk2Car (no nuScenes data).
            max_samples: Maximum number of samples to use (for debugging).
        """
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.slim_version = slim_version
        
        # Load annotations
        annotations_file = os.path.join(data_dir, f'talk2car_{split}.json')
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
            
        # If max_samples is specified, limit the number of samples
        if max_samples is not None:
            self.annotations = self.annotations[:max_samples]
            
        # Set paths for images
        if slim_version:
            self.image_dir = os.path.join(data_dir, 'images')
        else:
            # For full nuScenes version, images are stored in the nuScenes directory
            self.image_dir = os.path.join(data_dir, 'nuScenes', 'samples', 'CAM_FRONT')
        
        print(f"Loaded {len(self.annotations)} samples from {split} split")
    
    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index.
            
        Returns:
            A dictionary containing:
                - image: The image tensor
                - command: The natural language command
                - target_box: The bounding box coordinates [x1, y1, x2, y2]
                - sample_id: The sample ID
        """
        # Get annotation
        annotation = self.annotations[idx]
        
        # Load image
        image_path = os.path.join(self.image_dir, annotation['image_path'])
        image = Image.open(image_path).convert('RGB')
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        # Get command
        command = annotation['command']
        
        # Get target box coordinates
        target_box = torch.tensor(annotation['target_box'], dtype=torch.float32)
        
        # Create sample dictionary
        sample = {
            'image': image,
            'command': command,
            'target_box': target_box,
            'sample_id': annotation['sample_id']
        }
        
        return sample


def get_transform(split: str) -> transforms.Compose:
    """
    Get image transformations for different splits.
    
    Args:
        split: Dataset split, one of ['train', 'val', 'test'].
        
    Returns:
        Composition of image transformations.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize,
        ])


def build_talk2car_dataloader(data_dir: str,
                              split: str = 'train',
                              batch_size: int = 32,
                              num_workers: int = 4,
                              slim_version: bool = True,
                              max_samples: Optional[int] = None) -> DataLoader:
    """
    Build a DataLoader for the Talk2Car dataset.
    
    Args:
        data_dir: Path to the Talk2Car dataset.
        split: Dataset split, one of ['train', 'val', 'test'].
        batch_size: Batch size.
        num_workers: Number of workers for data loading.
        slim_version: Whether to use the slim version of Talk2Car (no nuScenes data).
        max_samples: Maximum number of samples to use (for debugging).
        
    Returns:
        DataLoader for the Talk2Car dataset.
    """
    # Get transformations
    transform = get_transform(split)
    
    # Create dataset
    dataset = Talk2CarDataset(
        data_dir=data_dir,
        split=split,
        transform=transform,
        slim_version=slim_version,
        max_samples=max_samples
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


# Example usage
if __name__ == '__main__':
    # Example path - adjust this to your actual data path
    data_dir = './data/talk2car'
    
    # Build dataloader
    train_dataloader = build_talk2car_dataloader(
        data_dir=data_dir,
        split='train',
        batch_size=32,
        num_workers=4
    )
    
    # Iterate over batches
    for batch in train_dataloader:
        images = batch['image']
        commands = batch['command']
        target_boxes = batch['target_box']
        
        print(f"Batch size: {len(images)}")
        print(f"Image shape: {images.shape}")
        print(f"Sample command: {commands[0]}")
        print(f"Sample target box: {target_boxes[0]}")
        
        # Only process one batch for this example
        break