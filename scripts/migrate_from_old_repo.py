#!/usr/bin/env python3
"""
Migrate code from old Talk2Car structure to new clean structure
"""

import os
import shutil
from pathlib import Path
import re

OLD_BASE = Path("/home/ubuntu/vlm_autonomous_mobility")
NEW_BASE = Path("/home/ubuntu/vlm-autonomous-mobility")

def update_imports_in_file(file_path):
    """Update imports to use new structure"""
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Update Talk2Car imports
    content = re.sub(
        r'from talk2car import get_talk2car_class',
        'from core.datasets.talk2car_minimal import get_talk2car_class',
        content
    )
    
    # Update relative imports if any
    content = re.sub(
        r'from finetune_qwen25vl_talk2car import',
        'from tasks.object_referral.dataset import',
        content
    )
    
    with open(file_path, 'w') as f:
        f.write(content)
    print(f"Updated imports in {file_path}")

def migrate_object_referral():
    """Migrate object referral code"""
    print("\n=== Migrating Object Referral ===")
    
    old_path = OLD_BASE / "qwen25vl"
    new_path = NEW_BASE / "tasks" / "object_referral"
    
    # Files to migrate
    files_to_migrate = {
        "finetune_qwen25vl_talk2car.py": {
            "dest": "train.py",
            "split": True  # This file contains multiple components
        },
        "evaluate_original_full_validation.py": {
            "dest": "evaluate.py",
            "split": False
        },
        "generate_test_predictions.py": {
            "dest": "inference.py",
            "split": False
        },
        "visualize_predictions.py": {
            "dest": str(NEW_BASE / "scripts" / "visualize_referral.py"),
            "split": False
        }
    }
    
    for old_file, config in files_to_migrate.items():
        src = old_path / old_file
        if config["dest"].startswith("/"):
            dst = Path(config["dest"])
        else:
            dst = new_path / config["dest"]
        
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            
            if config.get("split") and old_file == "finetune_qwen25vl_talk2car.py":
                # Split the large file into components
                split_training_file(src, new_path)
            else:
                shutil.copy2(src, dst)
                update_imports_in_file(dst)
                print(f"Copied {src} -> {dst}")

def split_training_file(src_file, dest_dir):
    """Split the large training file into modular components"""
    with open(src_file, 'r') as f:
        content = f.read()
    
    # Extract classes and functions
    # Save dataset class
    dataset_content = extract_class(content, "Talk2CarDataset")
    dataset_file = dest_dir / "dataset.py"
    with open(dataset_file, 'w') as f:
        f.write(generate_file_header("dataset"))
        f.write(dataset_content)
    
    # Save model-related functions
    model_content = extract_functions(content, ["setup_model_and_processor", "QwenTrackingModel"])
    model_file = dest_dir / "model.py"
    with open(model_file, 'w') as f:
        f.write(generate_file_header("model"))
        f.write(model_content)
    
    # Save training script
    train_content = extract_functions(content, ["main", "Talk2CarTrainer"])
    train_file = dest_dir / "train.py"
    with open(train_file, 'w') as f:
        f.write(generate_file_header("train"))
        f.write(train_content)
    
    print(f"Split {src_file} into dataset.py, model.py, and train.py")

def extract_class(content, class_name):
    """Extract a class definition from content"""
    # Simple extraction - you might need to adjust
    start = content.find(f"class {class_name}")
    if start == -1:
        return ""
    
    # Find the end of the class (next class or end of file)
    end = content.find("\nclass ", start + 1)
    if end == -1:
        end = len(content)
    
    return content[start:end]

def extract_functions(content, function_names):
    """Extract multiple functions"""
    result = []
    for func in function_names:
        start = content.find(f"def {func}")
        if start == -1:
            start = content.find(f"class {func}")
        if start != -1:
            end = content.find("\ndef ", start + 1)
            if end == -1:
                end = content.find("\nclass ", start + 1)
            if end == -1:
                end = len(content)
            result.append(content[start:end])
    return "\n\n".join(result)

def generate_file_header(module_type):
    """Generate appropriate imports for each module"""
    headers = {
        "dataset": """import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path
from core.datasets.talk2car_minimal import get_talk2car_class

""",
        "model": """import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import BitsAndBytesConfig

""",
        "train": """import os
import yaml
from pathlib import Path
import torch
from transformers import TrainingArguments, Trainer
from tasks.object_referral.dataset import Talk2CarDataset
from tasks.object_referral.model import setup_model_and_processor

"""
    }
    return headers.get(module_type, "")

def migrate_tracking():
    """Migrate tracking code"""
    print("\n=== Migrating Object Tracking ===")
    # Similar structure for tracking
    old_tracking = OLD_BASE / "qwen_tracking"
    new_tracking = NEW_BASE / "tasks" / "object_tracking"
    
    if old_tracking.exists():
        # Copy tracking files
        tracking_files = {
            "datasets/qwen_tracking_dataset_fixed.py": "dataset.py",
            "scripts/train_tracking.py": "train.py",
            "scripts/evaluate_tracking.py": "evaluate.py",
            "models/qwen_tracking_model.py": "model.py"
        }
        
        for old_file, new_file in tracking_files.items():
            src = old_tracking / old_file
            dst = new_tracking / new_file
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                update_imports_in_file(dst)
                print(f"Copied {src} -> {dst}")

def copy_config_files():
    """Copy configuration files"""
    print("\n=== Copying Config Files ===")
    
    # Update data paths config
    config_file = NEW_BASE / "config" / "data_paths.yaml"
    if config_file.exists():
        print(f"Config file already exists: {config_file}")

def create_test_script():
    """Create a test script to verify everything works"""
    test_script = NEW_BASE / "scripts" / "test_migration.py"
    
    content = '''#!/usr/bin/env python3
"""Test script to verify migration was successful"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

try:
    # Test imports
    from core.datasets.talk2car_minimal import get_talk2car_class
    print("✓ Core dataset import works")
    
    from tasks.object_referral.dataset import Talk2CarDataset
    print("✓ Object referral dataset import works")
    
    # Test data loading
    import yaml
    with open("config/data_paths.yaml", 'r') as f:
        config = yaml.safe_load(f)
    print("✓ Config file loads correctly")
    
    # Test Talk2Car minimal
    dataset = get_talk2car_class(
        root=config['talk2car']['commands'],
        split='val',
        slim=True
    )
    print(f"✓ Talk2Car loads: {len(dataset)} samples")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
'''
    
    with open(test_script, 'w') as f:
        f.write(content)
    
    os.chmod(test_script, 0o755)
    print(f"Created test script: {test_script}")

if __name__ == "__main__":
    print("Starting migration...")
    
    # Run migrations
    migrate_object_referral()
    migrate_tracking()
    copy_config_files()
    create_test_script()
    
    print("\n=== Migration Complete! ===")
    print("\nNext steps:")
    print("1. cd ~/vlm-autonomous-mobility")
    print("2. python scripts/test_migration.py")
    print("3. Fix any import errors")
    print("4. Test your training scripts")
