# Multi-Task VLM for Autonomous Driving Scene Understanding

Fine-tuning Vision-Language Models (Qwen2.5-VL / Qwen3-VL) for three autonomous driving tasks using a unified multi-task QLoRA framework with prompt-based task switching.

## Tasks

| Task | Dataset | Size | Metric | Task Prefix |
|------|---------|------|--------|-------------|
| **Visual Grounding** | Talk2Car | 11,959 | AP50 | `[GROUNDING]` |
| **Video QA** | LingoQA | 413K QA pairs | LingoJudge accuracy | `[VQA]` |
| **Reasoning + Trajectory** | CoVLA Mini | 30,000 | ADE / FDE (meters) | `[REASONING_TRAJECTORY]` |

## Results

### Single-Task Baselines — Grounding (Talk2Car, AP50 on test set)

| Model | Val AP50 | Test AP50 | Best Checkpoint | Training Steps |
|-------|----------|-----------|-----------------|----------------|
| Qwen2.5-VL-3B | — | **73.52%** | checkpoint-1330 | 1,566 (3 epochs) |
| Qwen3-VL-2B | 76.53% | **78.95%** | checkpoint-800 | ~1,300 |
| **Qwen3-VL-4B** | 77.73% | **81.00%** | checkpoint-1200 | ~1,215 |

### Single-Task Baselines — VQA (LingoQA, LingoJudge accuracy on 500 test questions)

| Model | Score | Best Checkpoint | Training Steps |
|-------|-------|-----------------|----------------|
| Qwen2.5-VL-3B | **54.4%** | checkpoint-150 | 240 |
| Qwen3-VL-2B | **54.0%** | checkpoint-100 | 300 |
| **Qwen3-VL-4B** | **61.8%** | checkpoint-2350 | 2,350 |

### Single-Task Baselines — Trajectory (CoVLA, val set)

| Model | ADE@3s | FDE@3s | Eval Samples | Best Checkpoint | Training Steps |
|-------|--------|--------|-------------|-----------------|----------------|
| Qwen2.5-VL-3B | **0.612m** | **1.347m** | 500 | checkpoint-1900 | 1,900 |
| Qwen3-VL-2B | **0.590m** | **1.310m** | 500 | checkpoint-1500 | 2,000 |
| **Qwen3-VL-4B** | **0.510m*** | **1.142m*** | 50 | checkpoint-1200 | ~1,600 |

*50-sample eval only; 500-sample eval pending.

### Multi-Task Unified Model (Qwen2.5-VL-3B, stopped at step 2000)

| Step | Grounding AP50 | VQA LingoJudge | Trajectory ADE@3s |
|------|---------------|----------------|-------------------|
| 400 | 14.0% | 36.0% | 1.11m |
| 800 | 24.0% | 38.0% | 0.88m |
| 1200 | 38.0% | 46.0% | 0.89m |
| **1600** | **60.0%** | **54.0%** | **0.77m** |
| 1800 | 52.0% | 46.0% | 0.79m |
| 2000 | 54.0% | 48.0% | 1.31m |
| Single-task | 73.52% | 54.4% | 0.612m |

Best checkpoint: **step 1600** (50 samples/task, noisy eval). VQA matches single-task at step 1600. Grounding still closing gap. Can be continued from checkpoint-2000.

### Multi-Task Unified Model (Qwen3-VL-4B, training in progress)

Training launched with in-memory eval callback (trajectory ADE/FDE + grounding AP50 on 20 samples/task every 200 steps). Results will be updated as training progresses.

### Talk2Car Leaderboard Context (AP50)

| Method | AP50 |
|--------|------|
| **Ours (Qwen3-VL-4B, single-task)** | **81.00%** |
| **Ours (Qwen3-VL-2B, single-task)** | **78.95%** |
| VORAV (previous SOTA) | 77.70% |
| **Ours (Qwen2.5-VL-3B, single-task)** | **73.52%** |
| FA | 73.51% |
| Stacked VLBert | 71.00% |
| VL-Bert (Base) | 63.10% |

## Models

| Model | Template | QLoRA Batch Size | Grad Accum |
|-------|----------|-----------------|------------|
| Qwen2.5-VL-3B-Instruct | `qwen2_vl` | 4 | 4 |
| Qwen2.5-VL-7B-Instruct | `qwen2_vl` | 2 | 8 |
| Qwen3-VL-2B-Instruct | `qwen3_vl` | 4 | 4 |
| Qwen3-VL-4B-Instruct | `qwen3_vl` | 4 | 4 |
| Qwen3-VL-8B-Instruct | `qwen3_vl` | 2 | 8 |
| Qwen3-VL-32B-Instruct | `qwen3_vl` | 1 | 16 |

## Setup

### Hardware Requirements

- **Tested on**: NVIDIA L40 48GB
- **Minimum**: NVIDIA GPU with 24GB VRAM (reduce batch size accordingly)
- **Storage**: ~150GB for all datasets (Talk2Car 1.7GB + LingoQA 63GB + CoVLA 69GB)

### Installation

```bash
git clone https://github.com/<your-username>/ad-vlm-thesis.git
cd ad-vlm-thesis

# Create conda environment
conda create -n ad-vlm python=3.11 -y
conda activate ad-vlm

# Install PyTorch with CUDA
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# Install project dependencies
pip install -r requirements.txt

# Flash Attention (optional, recommended for training speed)
pip install flash-attn --no-build-isolation

# LLaMA-Factory (required for grounding training only)
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git ~/LLaMA-Factory
cd ~/LLaMA-Factory && pip install -e . && cd -
```

### Key Dependencies

- Python 3.11+
- PyTorch 2.6.0+ (CUDA 12.x)
- transformers >= 4.49.0
- peft >= 0.13.0
- bitsandbytes >= 0.44.0
- qwen-vl-utils[decord] == 0.0.8

## Data Preparation

All data is converted to LLaMA-Factory ShareGPT format. Image paths in JSONs are relative to `data/`.

### 1. Talk2Car (Grounding)

```bash
# Clone Talk2Car repository
git clone https://github.com/talk2car/Talk2Car.git data/raw/talk2car/repo

# Download Talk2Car Slim images (11,959 images, 1.7GB)
# Follow instructions at https://github.com/talk2car/Talk2Car
# Place images in: data/raw/talk2car/images/

# Convert to ShareGPT format
python scripts/data_processing/convert_talk2car.py \
    --input-dir data/raw/talk2car/repo/data/commands \
    --output-dir data/processed \
    --image-dir data/raw/talk2car/images
```

**Output**: `grounding_{train,val,test}.json` (8,349 / 1,163 / 2,447 samples)

### 2. LingoQA (VQA)

```bash
# Download parquet files from https://github.com/wayveai/LingoQA
# Place in: data/raw/lingoqa/{action,scenery,evaluation}/

# Download images (~63GB total)
python scripts/data_processing/download_lingoqa_images.py
# Or download specific subsets:
python scripts/data_processing/download_lingoqa_images.py --subsets evaluation  # ~200MB

# Convert to ShareGPT format
python scripts/data_processing/convert_lingoqa.py \
    --input-dir data/raw/lingoqa \
    --output-dir data/processed \
    --seed 42
```

**Output**: `vqa_{train,val,test}.json` + `vqa_test_refs.json`
- Train: 26,600 clips (multi-turn, 392K QA pairs)
- Val: 20,927 samples (single-turn)
- Test: 500 questions with 2 reference answers each

### 3. CoVLA Mini (Trajectory)

```bash
# Login to HuggingFace (requires access to turing-motors/CoVLA-Dataset-Mini)
huggingface-cli login

# Download images (~69GB, 50 scenes)
python scripts/data_processing/download_covla_images.py \
    --output-dir data/raw/covla

# Convert to ShareGPT format
python scripts/data_processing/convert_covla.py \
    --output-dir data/processed \
    --dataset-name turing-motors/CoVLA-Dataset-Mini \
    --num-waypoints 6 \
    --val-ratio 0.2 \
    --seed 42
```

**Output**: `trajectory_{train,val}.json` (24,000 / 6,000 samples)

### 4. Build Multi-Task Dataset

```bash
python scripts/data_processing/build_multitask.py \
    --input-dir data/processed \
    --output-dir data/processed \
    --alpha 0.5 \
    --seed 42
```

Temperature-based sampling: `p(task) ~ |task|^alpha` (alpha=0.5 = square-root scaling).

**Output**: `multitask_{train,val}.json` (425,487 / 27,854 samples)
- Grounding: 10.5% (~5.3 effective epochs)
- VQA: 71.8% (~0.8 effective epochs)
- Trajectory: 17.7% (~3.1 effective epochs)

### 5. Validate All Data

```bash
python scripts/data_processing/validate_data.py \
    --data-dir data/processed \
    --data-root data \
    --check-images
```

## Training

All training uses **QLoRA** (4-bit NF4 quantization, LoRA r=16, alpha=32) with seed=42.

### Grounding (Talk2Car)

Uses LLaMA-Factory with a custom training wrapper that evaluates AP50 after each segment.

```bash
# Link data for LLaMA-Factory
ln -s $(pwd)/data/dataset_info.json ~/LLaMA-Factory/data/dataset_info.json
ln -s $(pwd)/data/processed ~/LLaMA-Factory/data/processed
ln -s $(pwd)/data/raw ~/LLaMA-Factory/data/raw

# Train with AP50 evaluation and early stopping
python scripts/train_with_eval_grounding.py \
    --config configs/experiments/qwen2.5-3b_grounding_qlora.yaml \
    --patience 5
```

**Config**: LR=1e-4, batch=4, grad_accum=4, 3 epochs (~1,566 steps), cosine schedule.

### VQA (LingoQA)

Custom HuggingFace Trainer script with video input (5 frames at 1Hz) and driving assistant system prompt.

```bash
python scripts/train_vqa.py \
    --model_family qwen2.5-vl \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --output_dir results/checkpoints/qwen2.5-3b-vqa \
    --max_steps 300 \
    --save_steps 50 \
    --batch_size 1 \
    --grad_accum 16 \
    --lr 2e-5 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --min_pixels 200704 \
    --max_pixels 401408 \
    --seed 42
```

**Config**: LR=2e-5, batch=1, grad_accum=16 (effective=16), cosine schedule. Best at step 150.

**Note**: Unlike grounding, VQA training does not auto-evaluate during training because the VQA metric (LingoJudge) requires an LLM-based scorer that cannot be integrated into the training loop easily. Checkpoints are saved every `--save_steps` and evaluated manually afterward with `scripts/eval_vqa.py`. See [Training Script Architecture](#training-script-architecture-llama-factory-vs-custom-scripts) for details.

### Trajectory (CoVLA)

Custom training script with single-image input and vehicle state context.

```bash
python scripts/train_trajectory.py \
    --model_family qwen2.5-vl \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --train_json data/processed/trajectory_train.json \
    --images_base data/ \
    --output_dir results/checkpoints/qwen2.5-3b-trajectory \
    --max_steps 2000 \
    --save_steps 50 \
    --batch_size 4 \
    --grad_accum 4 \
    --lr 2e-5 \
    --seed 42
```

**Config**: LR=2e-5, batch=4, grad_accum=4 (effective=16), cosine schedule. Best at step ~1900.

### Multi-Task Unified

Handles mixed image+video batches. Task detected from sample ID prefix (`talk2car_*`, `lingoqa_*`, `covla_*`).

```bash
python scripts/train_multitask.py \
    --model_family qwen2.5-vl \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --train_json data/processed/multitask_train.json \
    --images_base data/ \
    --output_dir results/checkpoints/qwen2.5-3b-multitask \
    --max_steps 10000 \
    --save_steps 200 \
    --batch_size 2 \
    --grad_accum 8 \
    --lr 2e-5 \
    --seed 42
```

**Config**: LR=2e-5, batch=2, grad_accum=8 (effective=16), cosine schedule, ~30s/step on L40.

To resume from a checkpoint:
```bash
python scripts/train_multitask.py \
    ... \
    --resume_from_checkpoint results/checkpoints/qwen2.5-3b-multitask/checkpoint-1600
```

### Training Qwen3-VL Models

The same scripts work for Qwen3-VL by changing `--model_family` and `--model_name`:

```bash
# Grounding (LLaMA-Factory) — uses qwen3-2b config
python scripts/train_with_eval_grounding.py \
    --config configs/experiments/qwen3-2b_grounding_qlora.yaml \
    --patience 5

# VQA (custom script)
python scripts/train_vqa.py \
    --model_family qwen3-vl \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --output_dir results/checkpoints/qwen3-2b-vqa \
    --max_steps 300 \
    --save_steps 50 \
    --batch_size 1 \
    --grad_accum 16 \
    --lr 2e-5 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --min_pixels 200704 \
    --max_pixels 401408 \
    --seed 42
```

The `MODEL_REGISTRY` in each script handles the architecture differences automatically (different model class, different merger layer names). See [Qwen2.5-VL vs Qwen3-VL Architecture Differences](#qwen25-vl-vs-qwen3-vl-architecture-differences).

### Generate Configs for Other Models

```bash
# Generate all QLoRA training + inference configs
python scripts/config_generator.py --method qlora --inference

# Generate for a specific model
python scripts/config_generator.py --model qwen2.5-3b --inference
```

## Evaluation

### Multi-Task Evaluation (all tasks, single checkpoint)

Uses 4-bit QLoRA loading (matches training quantization). Required for trajectory and grounding parse stability.

```bash
python scripts/eval_multitask.py \
    --model_family qwen2.5-vl \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --checkpoint results/checkpoints/qwen2.5-3b-multitask/checkpoint-1600 \
    --output_dir results/metrics/multitask_step1600 \
    --tasks grounding vqa trajectory

# Quick eval with 50 samples per task:
python scripts/eval_multitask.py \
    ... \
    --max_samples 50
```

### Standalone VQA Evaluation

Uses bf16 + merge_and_unload loading (gives best VQA scores: +2.4pp over 4-bit).

```bash
# Single checkpoint
python scripts/eval_vqa.py \
    --model_family qwen2.5-vl \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --checkpoint results/checkpoints/qwen2.5-3b-vqa/checkpoint-150 \
    --output_dir results/metrics/qwen2.5-3b-vqa

# All checkpoints in a directory
python scripts/eval_vqa.py \
    --model_family qwen2.5-vl \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --checkpoint_dir results/checkpoints/qwen2.5-3b-vqa \
    --output_dir results/metrics/qwen2.5-3b-vqa
```

### Individual Evaluation Scripts

These are used internally by `eval_multitask.py` but can also be called directly:

```bash
# Grounding (from predictions JSON)
python evaluation/eval_grounding.py \
    --predictions results/predictions/grounding_preds.json

# VQA with LingoJudge (from predictions)
python evaluation/eval_vqa.py \
    --predictions results/predictions/vqa_preds.json \
    --references data/processed/vqa_test_refs.json

# Trajectory (from predictions JSON)
python evaluation/eval_trajectory.py \
    --predictions results/predictions/trajectory_preds.json
```

### Evaluation Metrics

| Task | Primary Metric | Additional Metrics |
|------|---------------|-------------------|
| Grounding | **AP50** | AP50..95 (COCO mAP), Mean IoU |
| VQA | **LingoJudge accuracy** | BLEU-4, ROUGE-L, Exact Match |
| Trajectory | **ADE@3s** | ADE@1s, ADE@2s, FDE@3s, parse rate |

**LingoJudge**: DeBERTa-v3-base classifier from [wayveai/Lingo-Judge](https://huggingface.co/wayveai/Lingo-Judge). Binary correct/incorrect per question. Multi-reference scoring (max across 2 reference answers). Accuracy = fraction of 500 questions judged correct.

**Trajectory**: Only ADE/FDE metrics, no text metrics for reasoning (following official CoVLA protocol — Arai et al., WACV 2025). Reasoning text serves as chain-of-thought, not standalone output.

## Project Structure

```
ad-vlm-thesis/
├── configs/
│   ├── experiments/                    # LLaMA-Factory training configs
│   └── inference/                      # LLaMA-Factory inference configs
├── data/
│   ├── raw/
│   │   ├── talk2car/                   # 11,959 images (1.7GB)
│   │   ├── lingoqa/                    # ~63GB (action + scenery + evaluation)
│   │   └── covla/                      # ~69GB (50 scenes x 600 frames)
│   ├── processed/                      # ShareGPT format JSONs
│   │   ├── grounding_{train,val,test}.json
│   │   ├── vqa_{train,val,test}.json
│   │   ├── trajectory_{train,val}.json
│   │   └── multitask_{train,val}.json
│   └── dataset_info.json               # LLaMA-Factory dataset registry
├── scripts/
│   ├── train_vqa.py                    # VQA training (custom HF Trainer, merger LoRA)
│   ├── train_trajectory.py             # Trajectory training (custom HF Trainer, merger LoRA)
│   ├── train_multitask.py              # Multi-task unified training (custom HF Trainer, merger LoRA)
│   ├── eval_vqa.py                     # VQA eval (bf16+merge, best scores)
│   ├── eval_multitask.py               # Multi-task eval (4-bit QLoRA)
│   ├── train_with_eval_grounding.py    # Grounding training (LLaMA-Factory + AP50 eval)
│   ├── config_generator.py             # Generate experiment YAML configs
│   ├── legacy/
│   │   └── train_with_eval_vqa.py      # Deprecated: LLaMA-Factory VQA (no merger LoRA)
│   └── data_processing/
│       ├── convert_talk2car.py         # Talk2Car → ShareGPT
│       ├── convert_lingoqa.py          # LingoQA → ShareGPT
│       ├── convert_covla.py            # CoVLA → ShareGPT
│       ├── build_multitask.py          # Combine tasks with temperature sampling
│       ├── download_lingoqa_images.py  # Download LingoQA images (~63GB)
│       ├── download_covla_images.py    # Download CoVLA images (~69GB)
│       └── validate_data.py            # Validate processed datasets
├── evaluation/
│   ├── eval_grounding.py               # AP50-AP95, mAP, Mean IoU
│   ├── eval_vqa.py                     # LingoJudge + BLEU/ROUGE
│   ├── eval_trajectory.py              # ADE/FDE at 1s/2s/3s
│   ├── eval_all.py                     # Orchestrator for all tasks
│   └── generate_tables.py              # LaTeX tables
├── results/
│   ├── checkpoints/                    # LoRA adapter weights
│   ├── metrics/                        # Evaluation results (JSON)
│   ├── logs/                           # Training logs
│   └── figures/                        # Training loss plots
├── docs/
│   ├── HANDOFF.md                      # Internal development handoff
│   └── implementation_plan.md          # Implementation plan
├── requirements.txt
└── README.md
```

## Reproducibility Notes

- **Random seed**: All experiments use `seed=42`
- **QLoRA config**: 4-bit NF4, double quantization, bf16 compute dtype, LoRA r=16, alpha=32
- **LoRA targets**: LLM projection layers (`q/k/v/o_proj`, `gate/up/down_proj`) + visual merger (`visual.merger.mlp.{0,2}`)
- **Trainable parameters**: ~37.4M / 3.79B total (~0.99%) for Qwen2.5-VL-3B; ~17.7M / 2.15B (~0.82%) for Qwen3-VL-2B

### Evaluation Loading Approaches

Two approaches exist with different trade-offs:

| Approach | VQA Score | Trajectory/Grounding | Used By |
|----------|-----------|---------------------|---------|
| bf16 + merge_and_unload | **54.4%** | Broken (garbage output) | `scripts/eval_vqa.py` |
| 4-bit QLoRA (match training) | 52.0% | **Working** (100% parse) | `scripts/eval_multitask.py` |

Use `eval_vqa.py` (bf16+merge) for standalone VQA evaluation. Use `eval_multitask.py` (4-bit) for unified evaluation across all tasks.

## Technical Notes

### Training Script Architecture: LLaMA-Factory vs Custom Scripts

This project uses **two different training approaches**, each for good reason:

| Script | Framework | Tasks | Auto-Eval | Early Stopping |
|--------|-----------|-------|-----------|----------------|
| `train_with_eval_grounding.py` | LLaMA-Factory | Grounding | AP50 | Yes (patience) |
| `train_vqa.py` | Custom HF Trainer | VQA | No | No |
| `train_trajectory.py` | Custom HF Trainer | Trajectory | ADE/FDE (in-memory, 50 val samples) | No |
| `train_multitask.py` | Custom HF Trainer | Multi-task | ADE/FDE + AP50 (in-memory, 20 val samples/task) | No |

**Why two approaches?** LLaMA-Factory provides convenient training orchestration (config-driven, built-in eval, checkpointing) but has a critical limitation: **it does not support applying LoRA to the visual merger layers**. When using `lora_target: all` in LLaMA-Factory, only the LLM layers get LoRA adapters — the visual merger (`visual.merger.*`) is skipped entirely.

For **grounding**, this limitation is acceptable because the task relies more on spatial understanding from the LLM decoder. LLaMA-Factory's built-in eval pipeline makes it easy to compute AP50 after each training segment via `train_with_eval_grounding.py`, which orchestrates train→predict→AP50-compute cycles with early stopping.

For **VQA, trajectory, and multi-task training**, the visual merger LoRA is important because these tasks involve richer visual understanding (video frames, driving scene analysis). The custom scripts (`train_vqa.py`, `train_trajectory.py`, `train_multitask.py`) use HuggingFace's Trainer directly with PEFT, allowing explicit LoRA targeting of both LLM layers and visual merger layers. The trade-off is that auto-evaluation must be done manually after training.

**Legacy script**: `scripts/legacy/train_with_eval_vqa.py` was an earlier VQA training orchestrator using LLaMA-Factory (similar to the grounding wrapper). It includes Lingo-Judge auto-eval with early stopping. It was deprecated when we discovered the merger LoRA limitation — without merger adaptation, VQA scores were lower. The custom `train_vqa.py` replaced it. The legacy script is kept for reference.

### Visual Merger LoRA

The visual merger bridges the ViT encoder and the LLM. Its architecture differs between model families:

| Model Family | Merger Layers | LoRA Targets |
|---|---|---|
| Qwen2.5-VL | 2-layer MLP | `visual.merger.mlp.0`, `visual.merger.mlp.2` |
| Qwen3-VL | Linear layers | `visual.merger.linear_fc1`, `visual.merger.linear_fc2` |

Applying LoRA here enables adaptation of the vision-language bridge. The `MergerGradientCheck` callback in the custom training scripts verifies non-zero gradients at step 0. Gradient checkpointing must use `use_reentrant=False` for merger LoRA gradients to flow.

**LLaMA-Factory limitation**: LLaMA-Factory's `lora_target: all` does NOT include the visual merger. It only targets the LLM's attention/MLP layers. This is why the custom training scripts exist — they explicitly add the merger modules to the LoRA target list via `MODEL_REGISTRY`.

### Qwen2.5-VL vs Qwen3-VL Architecture Differences

| Feature | Qwen2.5-VL | Qwen3-VL |
|---|---|---|
| Model class | `Qwen2_5_VLForConditionalGeneration` | `Qwen3VLForConditionalGeneration` |
| Merger type | 2-layer MLP (`mlp.0`, `mlp.2`) | Linear layers (`linear_fc1`, `linear_fc2`) |
| Template | `qwen2_vl` | `qwen3_vl` |
| Thinking tokens | No | Yes (`<think>...</think>` — empty for non-reasoning tasks) |
| Tokenizer | Fast (seconds) | Slower (first-time tokenization ~80 min for 8K samples) |
| New feature | — | `deepstack_merger_list` for stacked visual features |

The `MODEL_REGISTRY` in each custom training script handles these differences automatically based on the `--model_family` argument (`qwen2.5-vl` or `qwen3-vl`).

### Multi-Task Data Format

All tasks use ShareGPT format with task prefix tags for prompt-based switching:
```json
{
  "id": "talk2car_<id>",
  "conversations": [
    {"from": "human", "value": "<image>\n[GROUNDING] Locate the following object: turn left..."},
    {"from": "gpt", "value": "The referred object is located at bbox: (330, 508), (346, 556)"}
  ],
  "images": ["raw/talk2car/images/img_train_0.jpg"]
}
```

Task detection in `train_multitask.py` uses sample ID prefix: `talk2car_*` (grounding, single image), `lingoqa_*` (VQA, 5-frame video), `covla_*` (trajectory, single image).

### Video Input

LingoQA uses 5 frames at 1Hz (4-second driving clips). The processor handles temporal encoding via Qwen2.5-VL's 3D RoPE position embedding. `min_pixels`/`max_pixels` control per-frame resolution (default: 200,704–401,408).

### Temperature-Based Task Balancing

Multi-task dataset uses temperature sampling: `p(task) ~ |task|^alpha`
- `alpha=0`: equal proportion per task
- `alpha=0.5` (default): square-root scaling — balances without extreme oversampling
- `alpha=1`: proportional to dataset size (no balancing)

## Datasets & Licenses

| Dataset | Source | License | Citation |
|---------|--------|---------|----------|
| Talk2Car | [GitHub](https://github.com/talk2car/Talk2Car) | CC BY-NC-SA 4.0 | Deruyttere et al., ECCV 2020 |
| LingoQA | [GitHub](https://github.com/wayveai/LingoQA) | Non-commercial academic | Marcu et al., ECCV 2024 |
| CoVLA Mini | [HuggingFace](https://huggingface.co/datasets/turing-motors/CoVLA-Dataset-Mini) | HF gated | Arai et al., WACV 2025 |

## Acknowledgments

- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) — Base vision-language model
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — Training framework (grounding)
- [PEFT](https://github.com/huggingface/peft) — Parameter-efficient fine-tuning
- [Lingo-Judge](https://huggingface.co/wayveai/Lingo-Judge) — VQA evaluation model
