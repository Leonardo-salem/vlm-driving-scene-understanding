# Vision-Language Models for Autonomous Mobility

Master thesis project on fine-tuning vision-language models for scene understanding in autonomous driving.

##  Key Results

| Task | Dataset | Model | Performance |
|------|---------|-------|-------------|
| Object Referral | Talk2Car | Qwen2.5-VL (LoRA) | **71.61% AP50** |
| Object Tracking | Refer-KITTI | Qwen2.5-VL | In Progress |
| Segmentation | TBD | - | Planned |
| VQA | TBD | - | Planned |

## Features
- 71.61% AP50 
- Modular architecture for multiple vision-language tasks
- Efficient QLoRA fine-tuning (16GB GPU compatible)
- Clean, extensible codebase

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/vlm-autonomous-mobility.git
cd vlm-autonomous-mobility

2. Create conda environment:
```bash
conda env create -f environment.yml
conda activate vlm-mobility

3. Configure data paths:
Edit
```bash
config/data_paths.yaml
with your Talk2Car data location

4. Download model checkpoint:
-Download from Google Drive (TODO: i need to add the link)
-Place in "outputs/models/"

## Usage


Object Referral Evaluation
```bash
python tasks/object_referral/evaluate.py

# Results: 71.61% AP50 on Talk2Car validation set

## Training

```bash
python tasks/object_referral/train.py --config config/training_config.yaml

## Project Structure

vlm-autonomous-mobility/
├── config/                 # Configuration files
├── core/                   # Core utilities and datasets
├── tasks/                  # Task-specific implementations
│   ├── object_referral/   # Talk2Car object referral
│   ├── object_tracking/   # Refer-KITTI tracking
│   ├── segmentation/      # (Future)
│   └── vqa/               # (Future)
├── scripts/               # Utility scripts
└── outputs/               # Model checkpoints and results


## Requirements
The code is tested on L40 48 GB, cuda 12.2, python 3.9






# Vision-Language Models for Autonomous Mobility

Master thesis project on fine-tuning vision-language models for scene understanding in autonomous driving.

## Table of Contents
- [Overview](#overview)
- [Key Results](#key-results)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Training](#training)
- [Evaluation](#evaluation)
- [Results](#results)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

## Overview

This project implements vision-language models for multiple autonomous driving tasks:
- **Object Referral**: Identifying objects in driving scenes from natural language descriptions
- **Object Tracking**: Tracking referred objects across video frames
- **Segmentation** (Planned): Semantic segmentation from text queries
- **VQA** (Planned): Visual question answering for driving scenarios
- ...

## Key Results

| Task | Dataset | Model | Performance |
|------|---------|-------|-------------|
| Object Referral | Talk2Car | Qwen2.5-VL (LoRA) | **71.61% AP50** |
| Object Tracking | Refer-KITTI | Qwen2.5-VL (LoRA) | **35.49% HOTA** (87.94% AssA) |
| Segmentation | TBD | - | Planned |
| VQA | TBD | - | Planned |

## Installation

### Prerequisites
- Python 3.9+
- CUDA 12.2 (for GPU support)
- 16-24 GB+ GPU memory (for QLoRA fine-tuning)

### Step 1: Clone the Repository
```bash
git clone https://github.com/Leonardo-salem/vlm-autonomous-mobility.git
cd vlm-autonomous-mobility
```

### Step 2: Create Conda Environment
```bash
# Create environment from yml file
conda env create -f environment.yml

# Activate the environment
conda activate vlm-mobility
```

### Step 3: Install PyTorch
Install Pytorch according to your cuda version. Note: this repo tested on cuda 12.2
### Step 4: Verify Installation
```bash
# Check if all imports work
python -c "import torch; import transformers; import peft; print('All packages imported successfully!')"

# Check GPU availability
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"
```

## Dataset Setup

### Talk2Car Dataset
1. Download the filtered clean Talk2Car dataset from "i need to add my cloud or google drive where i storted the cleaned dataset"

2. Expected directory structure:
```
/path/to/talk2car/
├── images/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
└── commands/
    ├── train_commands.json
    ├── val_commands.json
    └── test_commands.json
```

### Refer-KITTI Dataset
1. Download Refer-KITTI-V2 dataset from the official source
2. Download KITTI tracking images (data_tracking_image_2)
3. Expected directory structure:
```
/path/to/refer-kitti-v2/
├── expression/
│   ├── 0000/
│   ├── 0001/
│   └── ...
├── labels_with_ids/
│   └── image_02/
└── ...

/path/to/data_tracking_image_2/
└── training/
    └── image_02/
        ├── 0000/
        ├── 0001/
        └── ...
```

### Configure Data Paths
Edit `config/data_paths.yaml` with your dataset paths:
```yaml
talk2car:
  root: /path/to/talk2car
  images: /path/to/talk2car/images
  commands: /path/to/talk2car

refer_kitti:
  root: /path/to/refer-kitti-v2
  images: /path/to/data_tracking_image_2

models:
  qwen_base: Qwen/Qwen2.5-VL-7B-Instruct
  checkpoints_dir: ./outputs/models
```

## Usage

### Quick Test
After installation, verify everything works:
```bash
# Test object tracking module
python scripts/test_tracking.py

# Test with comprehensive checks
python scripts/test_tracking_full.py
```

### Object Referral (Talk2Car)
```bash
# Training
python tasks/object_referral/train.py

# Evaluation on validation set
python tasks/object_referral/evaluate.py

# Generate test predictions
python tasks/object_referral/inference.py
```

### Object Tracking (Refer-KITTI)
```bash
# Training
python tasks/object_tracking/train.py

# Evaluation with HOTA metrics
# First generate predictions (this takes ~2.5 hours for full test set)
python scripts/generate_predictions_for_hota.py --checkpoint path/to/checkpoint

# Then calculate HOTA metrics
python scripts/simple_hota_evaluation.py
```

## Project Structure

```
vlm-autonomous-mobility/
├── config/                 # Configuration files
│   └── data_paths.yaml    # Dataset paths configuration
├── core/                   # Core utilities and datasets
│   ├── datasets/          # Dataset implementations
│   └── utils/             # Utility functions
├── tasks/                  # Task-specific implementations
│   ├── object_referral/   # Talk2Car object referral
│   │   ├── config.py      # Task configuration
│   │   ├── dataset.py     # Dataset loader
│   │   ├── model.py       # Model architecture
│   │   ├── train.py       # Training script
│   │   ├── evaluate.py    # Evaluation script
│   │   └── inference.py   # Inference script
│   ├── object_tracking/   # Refer-KITTI tracking
│   │   └── ...           # Similar structure
│   ├── segmentation/      # (Future)
│   └── vqa/               # (Future)
├── scripts/               # Utility scripts
│   ├── test_tracking.py   # Test tracking module
│   ├── generate_predictions_for_hota.py  # Generate tracking predictions
│   └── simple_hota_evaluation.py         # Calculate HOTA metrics
├── outputs/               # Model checkpoints and results
│   ├── models/            # Saved model checkpoints
│   └── predictions/       # Prediction results
├── environment.yml        # Conda environment file
├── requirements.txt       # Pip requirements
└── README.md             # This file
```

## Training

### Training Configuration
Training parameters can be modified in the respective config files:
- Object Referral: `tasks/object_referral/config.py`
- Object Tracking: `tasks/object_tracking/config.py`

Key parameters:
- `num_train_epochs`: Number of training epochs
- `per_device_train_batch_size`: Batch size per GPU
- `learning_rate`: Learning rate
- `lora_r`: LoRA rank (for QLoRA fine-tuning)

### Start Training
```bash
# Object Referral
python tasks/object_referral/train.py

# Object Tracking  
python tasks/object_tracking/train.py

# Monitor GPU usage during training
watch -n 1 nvidia-smi
```

### Resume Training
Training automatically resumes from the latest checkpoint if available.

## Evaluation

### Metrics
- **Object Referral**: AP50 (Average Precision at IoU threshold 0.5)
- **Object Tracking**: 
  - HOTA (Higher Order Tracking Accuracy) - Overall tracking performance
  - DetA (Detection Accuracy) - Object detection quality
  - AssA (Association Accuracy) - Tracking consistency across frames

### Running Evaluation
```bash
# Object Referral evaluation
python tasks/object_referral/evaluate.py

# Object Tracking evaluation with HOTA
python scripts/generate_predictions_for_hota.py --checkpoint outputs/models/qwen25vl-tracking/checkpoint-XXX
python scripts/simple_hota_evaluation.py
```

## Results

### Object Referral (Talk2Car)
### Object Tracking (Refer-KITTI)
## Requirements

### Hardware Requirements
- GPU: (tested on NVIDIA L40 48GB)
- Storage: 100GB+ for datasets and checkpoints

### Software Requirements
See `environment.yml` for complete list. Key packages:
- PyTorch >= 2.0.0
- Transformers >= 4.52.0
- PEFT (for LoRA/QLoRA)
- qwen-vl-utils
- accelerate
- bitsandbytes (for QLoRA)

## Troubleshooting

### Dataset Not Found
- Check paths in `config/data_paths.yaml`
- Ensure dataset directory structure matches expected format
- Use absolute paths instead of relative paths

### Import Errors
```bash
# Ensure conda environment is activated
conda activate vlm-mobility

# Reinstall requirements
pip install -r requirements.txt
```
