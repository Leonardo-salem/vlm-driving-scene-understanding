# Vision-Language Models for Autonomous Mobility

Master thesis project on fine-tuning vision-language models for scene understanding in autonomous driving.

## 🏆 Key Results

| Task | Dataset | Model | Performance |
|------|---------|-------|-------------|
| Object Referral | Talk2Car | Qwen2.5-VL (LoRA) | **71.61% AP50** |
| Object Tracking | Refer-KITTI | Qwen2.5-VL | In Progress |
| Segmentation | TBD | - | Planned |
| VQA | TBD | - | Planned |

## Features
- State-of-the-art object referral (71.61% AP50 vs. 50% baseline)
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

