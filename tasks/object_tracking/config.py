# tasks/object_tracking/config.py
from dataclasses import dataclass
from pathlib import Path
import os

@dataclass
class TrackingConfig:
    """Configuration for Refer-KITTI tracking fine-tuning"""
    # Model
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    
    # Dataset paths - will be loaded from config/data_paths.yaml
    refer_kitti_root: str = ""
    kitti_images_root: str = ""
    
    # Training
    output_dir: str = "./outputs/models/qwen25vl-tracking"
    num_train_epochs: int = 10
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    
    # QLoRA
    use_qlora: bool = True
    lora_r: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    
    # Tracking specific
    num_frames: int = 3  # Number of frames to process at once
    
    # Hardware
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    
    # Logging
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 3
    
    @classmethod
    def from_yaml(cls, yaml_path=None):
        """Load config from yaml file"""
        import yaml
        
        # Load data paths
        with open('config/data_paths.yaml', 'r') as f:
            data_config = yaml.safe_load(f)
        
        config = cls()
        config.refer_kitti_root = data_config['refer_kitti']['root']
        config.kitti_images_root = data_config['refer_kitti']['images']
        
        # Load training config if provided
        if yaml_path and os.path.exists(yaml_path):
            with open(yaml_path, 'r') as f:
                training_config = yaml.safe_load(f)
                for key, value in training_config.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
        
        return config
