from dataclasses import dataclass
from pathlib import Path
import os

@dataclass
class Talk2CarConfig:
    """Configuration for Talk2Car fine-tuning"""
    # Model
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    
    # Dataset paths - updated to use config file
    talk2car_root: str = ""  # Will be loaded from config/data_paths.yaml
    use_slim: bool = True
    
    # Training
    output_dir: str = "./outputs/models/qwen25vl-talk2car"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    
    # QLoRA
    use_qlora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    
    # Hardware
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    
    # Logging
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 3
    early_stopping_patience: int = 5
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_iou_50"
    greater_is_better: bool = True
    
    @classmethod
    def from_yaml(cls, yaml_path=None):
        """Load config from yaml file"""
        import yaml
        
        # Load data paths
        with open('config/data_paths.yaml', 'r') as f:
            data_config = yaml.safe_load(f)
        
        config = cls()
        config.talk2car_root = data_config['talk2car']['root']
        
        # Load training config if provided
        if yaml_path and os.path.exists(yaml_path):
            with open(yaml_path, 'r') as f:
                training_config = yaml.safe_load(f)
                for key, value in training_config.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
        
        return config
