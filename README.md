# Vision-Language Models for Autonomous Mobility

 Fine tuning vision language models for scene understanding in autonomous driving.

## Key Results

| Task | Dataset | Model | Performance |
|------|---------|-------|-------------|
| Object Referral | Talk2Car | Qwen2.5-VL-7B (QLoRA) | **77.85% AP50** |

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Leonardo-salem/vlm-autonomous-mobility.git
cd vlm-autonomous-mobility
```

2. Create conda environment:
```bash
conda env create -f environment.yml
conda activate vlm-mobility
```

3. Install PyTorch from their website according to your cuda version

4. Install the package in development mode:
```bash
pip install -e .
```

5. Configure data paths:
```bash
# Edit config/data_paths.yaml with your Talk2Car dataset location
nano config/data_paths.yaml
```

## Verify Installation
```bash
# Check if imports work
python -c "import torch; import transformers; import peft; print('All packages imported successfully!')"

# Check GPU availability
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"
```

## Usage

### Training
```bash
python tasks/object_referral/train.py
```

### Inference
```bash
python tasks/object_referral/inference.py
```

### Evaluation (You should first install the Talk2Car repo and run this command inside it with the predection json file)
```bash
python eval.py --root ./data --version test --predictions talk2car_test_predictions_checkpoint2200_complete.json
```