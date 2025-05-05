# Vision Language Models for Object Referring in Autonomous Driving

This repository implements a framework for fine-tuning vision language models (VLMs) for object referring tasks in autonomous driving scenarios. The implementation uses OWL-ViT as the base model and fine-tunes it with Low-Rank Adaptation (LoRA) using the PEFT library on autonomous driving datasets like Talk2Car.

## Overview

Object referring in autonomous driving is the task of identifying objects in a scene based on natural language descriptions. For example, given the command "stop behind the red car in front of us", the system should identify the specific red car being referenced. This capability is crucial for human-vehicle interaction in autonomous driving systems.

This project provides:
1. Data loaders for autonomous driving datasets (Talk2Car)
2. OWL-ViT model implementation with PEFT LoRA fine-tuning
3. Training and evaluation pipelines
4. Inference scripts for deployment

## File Structure

The project is organized as follows:

```
vlm_object_referring/
│
├── data/                           # Data storage directory
│   ├── talk2car/                   # Talk2Car dataset
│   ├── nuprompt/                   # NuPrompt dataset (optional)
│   └── refer_kitti/                # Refer-KITTI dataset (optional)
│
├── src/                            # Source code
│   ├── data/                       # Data processing modules
│   │   ├── __init__.py
│   │   ├── talk2car_dataset.py     # Talk2Car dataset class 
│   │   ├── transforms.py           # Data transformations
│   │   └── utils.py                # Data utilities
│   │
│   ├── models/                     # Model architectures
│   │   ├── __init__.py
│   │   ├── owlvit.py               # OWL-ViT implementation with PEFT LoRA
│   │   └── losses.py               # Loss functions
│   │
│   ├── training/                   # Training modules
│   │   ├── __init__.py
│   │   ├── trainer.py              # Trainer class with PEFT support
│   │   └── config.py               # Training configurations
│   │
│   ├── evaluation/                 # Evaluation modules
│   │   ├── __init__.py
│   │   ├── metrics.py              # Evaluation metrics
│   │   └── visualize.py            # Visualization tools
│   │
│   └── utils/                      # Utility functions
│       ├── __init__.py
│       ├── logger.py               # Logging utilities
│       └── misc.py                 # Miscellaneous utilities
│
├── configs/                        # Configuration files
│   ├── data/
│   │   └── talk2car.yaml           # Talk2Car dataset config
│   ├── model/
│   │   └── owlvit_lora.yaml        # OWL-ViT with LoRA config
│   └── training/
│       └── default.yaml            # Default training config
│
├── notebooks/                      # Jupyter notebooks for exploration
│   ├── dataset_exploration.ipynb   # Dataset exploration
│   └── model_visualization.ipynb   # Model visualization
│
├── scripts/                        # Useful scripts
│   ├── train.py                    # Training script
│   ├── evaluate.py                 # Evaluation script
│   └── inference.py                # Inference script
│
├── requirements.txt                # Project dependencies
├── setup.py                        # Package setup
└── README.md                       # Project documentation
```

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- Transformers 4.25+
- PEFT (Parameter-Efficient Fine-Tuning)
- OpenCV
- Matplotlib
- PyYAML

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/vlm_object_referring.git
cd vlm_object_referring

# Install dependencies
pip install -r requirements.txt
```

## Dataset Preparation

### Talk2Car Dataset

The Talk2Car dataset is built on top of the nuScenes dataset and contains natural language commands for self-driving cars. It provides a "slim" version that doesn't require downloading the entire nuScenes dataset.

1. Download the Talk2Car dataset:
```bash
mkdir -p data/talk2car
cd data/talk2car
wget https://www.dropbox.com/s/kcowmkwhjt84hve/talk2car_slim.zip
unzip talk2car_slim.zip
```

2. Verify the dataset structure:
```
data/talk2car/
├── talk2car_train.json
├── talk2car_val.json
├── talk2car_test.json
└── images/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

## Key Components and Files

### Data Loading (`src/data/talk2car_dataset.py`)

This file contains the `Talk2CarDataset` class and related functions for loading and preprocessing the Talk2Car dataset. It handles:
- Loading images and annotations
- Applying transformations 
- Creating data batches

### Model Implementation (`src/models/owlvit.py`)

This file implements `OwlVITObjectReferring` class, which:
- Integrates OWL-ViT with PEFT LoRA for efficient fine-tuning
- Provides methods for object prediction and visualization
- Handles saving and loading models with PEFT adapters

### Training Pipeline (`src/training/trainer.py`)

This file contains the `ObjectReferringTrainer` class, which:
- Manages the training process
- Implements the training and validation loops
- Handles checkpointing and logging
- Supports LoRA fine-tuning via PEFT

### Evaluation (`src/evaluation/metrics.py`)

This file provides metrics and tools for evaluating model performance, including:
- IoU and GIoU calculations
- Accuracy metrics for different thresholds
- Visualization of model predictions

### Inference (`scripts/inference.py`)

This script allows running inference on new images, videos, or webcam feed, supporting:
- Single image prediction
- Batch processing of folders
- Video processing
- Real-time webcam inference

## Training

### Configuration

The training configuration is specified in YAML files located in the `configs` directory. You can customize various parameters such as learning rate, batch size, and model architecture.

### Fine-tuning with LoRA

To train the model with LoRA fine-tuning:

```bash
python scripts/train.py --config configs/talk2car_owlvit_lora.yaml
```

Training progress can be monitored using TensorBoard:

```bash
tensorboard --logdir logs/talk2car_owlvit_lora
```

## Evaluation

To evaluate the trained model:

```bash
python scripts/evaluate.py --config configs/talk2car_owlvit_lora_eval.yaml
```

This will compute metrics such as IoU and accuracy at different thresholds and generate visualizations of model predictions.

## Inference

The inference script supports various modes:

### Process a Single Image

```bash
python scripts/inference.py \
    --checkpoint logs/talk2car_owlvit_lora/checkpoints/best \
    --text_query "the red car in front of me" \
    --mode image \
    --input data/test_images/image1.jpg \
    --output output/image1_result.jpg
```

### Process a Video

```bash
python scripts/inference.py \
    --checkpoint logs/talk2car_owlvit_lora/checkpoints/best \
    --text_query "the pedestrian crossing the street" \
    --mode video \
    --input data/test_videos/video1.mp4 \
    --output output/video1_result.mp4
```

### Process Webcam Feed

```bash
python scripts/inference.py \
    --checkpoint logs/talk2car_owlvit_lora/checkpoints/best \
    --text_query "the car on the right" \
    --mode camera
```

## Model Architecture

The system uses OWL-ViT (Open-World Localization with Vision Transformers) as the base model, which combines:

1. A vision encoder based on Vision Transformer (ViT)
2. A text encoder for processing language queries
3. Detection heads for object localization

For efficient fine-tuning, we use the PEFT library to apply Low-Rank Adaptation (LoRA) to the model, which:
- Only trains a small set of adapter parameters 
- Significantly reduces memory requirements while maintaining performance
- Enables faster training on consumer-grade hardware

## Acknowledgments

This project builds upon several open-source projects and research papers:

- OWL-ViT: [Simple Open-Vocabulary Object Detection with Vision Transformers](https://arxiv.org/abs/2205.06230)
- Talk2Car: [Talk2Car: Taking Control of Your Self-Driving Car](https://github.com/talk2car/Talk2Car)
- PEFT: [PEFT: Parameter-Efficient Fine-Tuning of Billion-Scale Models on Low-Resource Hardware](https://huggingface.co/docs/peft)
- LoRA: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)

## License

This project is released under the MIT License.