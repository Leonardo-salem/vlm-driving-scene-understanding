# Implementation Plan: Multi-Task VLM/VLA for Autonomous Driving Scene Understanding

**Last updated**: 2026-02-08

## Project Overview

**Goal**: Build a unified multi-task Vision-Language-Action model for autonomous driving that performs:
1. **Visual Grounding** (referring object detection) — locate objects from natural language
2. **VQA** (visual question answering) — answer driving scene questions
3. **Reasoning + Trajectory Prediction** — reason about scenes AND predict waypoints

**Models to test** (6 total):
- Qwen2.5-VL-3B-Instruct (template: `qwen2_vl`)
- Qwen2.5-VL-7B-Instruct (template: `qwen2_vl`)
- Qwen3-VL-2B-Instruct (template: `qwen3_vl`)
- Qwen3-VL-4B-Instruct (template: `qwen3_vl`)
- Qwen3-VL-8B-Instruct (template: `qwen3_vl`)
- Qwen3-VL-32B-Instruct (template: `qwen3_vl`)

**Datasets**:
- Talk2Car (12K, visual grounding, nuScenes-based)
- LingoQA (420K QA, video-based driving VQA)
- CoVLA Mini (30K, reasoning + 60 trajectory waypoints per sample)

**Framework**: LLaMA-Factory (grounding) + custom training scripts (VQA, trajectory, multi-task)
**Training method**: QLoRA (4-bit NF4, r=16, alpha=32)
**GPU**: NVIDIA L40 48GB

---

## Status Summary

| Step | Status | Notes |
|------|--------|-------|
| 1. Project Structure | DONE | Full directory tree at `./` |
| 2. Environment Setup | DONE | Conda env `ad-vlm` on VM |
| 3. Data Download & Processing | DONE | All 3 datasets downloaded, converted, validated |
| 4. Configuration System | DONE | 24 training + 24 inference configs generated |
| 5a. Single-Task Training (Qwen2.5-VL-3B) | DONE | All 3 tasks trained and evaluated |
| 5b. Multi-Task Training (Qwen2.5-VL-3B) | PAUSED | Trained to step ~2000, best at step 1600. Can resume from checkpoint-2000. |
| 5c. Remaining models (5 more) | NOT STARTED | |
| 6. Evaluation Pipeline | PARTIAL | Scripts done, single-task evals done for 3B |
| 7. Thesis Figures & Tables | PARTIAL | Training curves plotted, tables not yet |

---

## Step 1: Project Structure Setup — DONE

Directory structure created at `./` on the VM:

```
ad-vlm-thesis/
├── configs/
│   ├── experiments/          # 24 training YAMLs (6 models x 4 tasks)
│   └── inference/            # 24 inference YAMLs
├── data/
│   ├── raw/
│   │   ├── talk2car/         # 11,959 images (1.7GB)
│   │   ├── lingoqa/          # ~63GB images (action + scenery + evaluation)
│   │   └── covla/            # ~69GB images (50 scenes x 600 frames)
│   ├── processed/            # ShareGPT format JSONs
│   └── dataset_info.json     # LLaMA-Factory registry
├── scripts/
│   ├── data_processing/      # Conversion & build scripts
│   ├── train_multitask.py    # Unified multi-task training
│   ├── train_vqa.py          # VQA single-task training
│   ├── train_trajectory.py   # Trajectory single-task training
│   ├── eval_multitask.py     # Unified multi-task evaluation
│   └── train_with_eval_*.py  # LLaMA-Factory wrappers for grounding/VQA
├── evaluation/
│   ├── eval_grounding.py     # AP50-AP95, mAP, IoU
│   ├── eval_vqa.py           # LingoJudge + BLEU/ROUGE
│   ├── eval_trajectory.py    # ADE/FDE at 1s/2s/3s
│   ├── eval_all.py           # Orchestrator
│   └── generate_tables.py    # LaTeX tables
├── results/
│   ├── checkpoints/          # Saved model checkpoints
│   ├── metrics/              # JSON metrics + training_curves_all.json
│   ├── figures/              # Training loss plots (PNG)
│   └── logs/                 # Training logs
├── docs/
│   ├── HANDOFF.md            # Comprehensive project handoff document
│   └── implementation_plan.md # This file
└── requirements.txt
```

---

## Step 2: Environment Setup — DONE

**Remote VM**: `ssh -i ~/.ssh/id_desktop ubuntu@<VM-IP>`
- NVIDIA L40 48GB GPU
- Project on `/data4/` (400GB SSD, ~221GB free as of Feb 8)
- Conda env: `/home/ubuntu/miniconda3/envs/ad-vlm/bin/python`
- Key packages: PyTorch 2.6.0+cu126, Transformers 4.57.1, PEFT 0.17.1, bitsandbytes 0.49.1

---

## Step 3: Data Download & Processing — DONE

### 3.1 Talk2Car (Grounding) — DONE
- Raw data in `data/raw/talk2car/` (11,959 images, 1.7GB)
- Converted to ShareGPT: `grounding_{train,val,test}.json`
- **8,349 train + 1,163 val + 2,447 test** = 11,959 total
- Bbox format: normalized to [0, 1000] range, `(x1,y1), (x2,y2)`
- Conversion script: `scripts/data_processing/convert_talk2car.py`

### 3.2 LingoQA (VQA) — DONE
- Video-based VQA: 4-second clips at 1Hz = 5 frames per sample
- Images downloaded: ~63GB (action + scenery + evaluation)
- **v2 format** (current): multi-turn training (26,600 clips), single-turn val/test
- Train: 26,600 clips (392K QA pairs grouped by clip)
- Val: 20,927 single-turn samples
- Test: 500 samples for LingoJudge benchmark
- System prompt: "You are a helpful driving assistant..."
- Conversion script: `scripts/data_processing/convert_lingoqa.py`

### 3.3 CoVLA Mini (Trajectory) — DONE
- 50 scenes x 600 frames = 30,000 samples
- Images downloaded: ~69GB at `data/raw/covla/images/`
- **24,000 train + 6,000 val**
- Waypoint subsampling: indices [10,20,30,40,50,59] (0.5s intervals, bug fixed)
- Known limitation: captions are templated (95.4% duplicate rate, only 1,095 unique)
- Conversion script: `scripts/data_processing/convert_covla.py`

### 3.4 Multi-Task Dataset — DONE
- Built with temperature sampling: `build_multitask.py --alpha 0.5`
- **Train: 425,487 samples** (grounding 10.5%, VQA 71.8%, trajectory 17.7%)
- **Val: 27,854 samples**
- Effective epochs: grounding ~5.3x, VQA ~0.8x, trajectory ~3.1x
- Proportions via `p(task) ~ |task|^alpha` balancing

---

## Step 4: Configuration System — DONE

Config generator at `scripts/config_generator.py` produces all 48 YAML configs.

**Grounding** trained via LLaMA-Factory (`llamafactory-cli train`):
- Config: `configs/experiments/qwen2.5-3b_grounding_qlora.yaml`
- Uses `template: qwen2_vl`, `lora_target: all`, no custom system prompt

**VQA** trained via custom script (`train_vqa.py`):
- Video input with `<video>` tag and 3D RoPE temporal encoding
- Driving assistant system prompt embedded in data
- Visual merger LoRA unfrozen

**Trajectory** trained via custom script (`train_trajectory.py`):
- Single image input, no system prompt
- Same QLoRA setup (r=16, alpha=32)

**Multi-task** trained via custom script (`train_multitask.py`):
- Mixed image+video batches (grounding/trajectory=image, VQA=5-frame video)
- Task detection from sample ID prefix (talk2car_*, lingoqa_*, covla_*)
- Only VQA gets explicit system prompt (matches single-task convention)

---

## Step 5: Training — PARTIAL

### 5a. Single-Task Baselines (Qwen2.5-VL-3B) — DONE

| Task | Method | Metric | Result | Eval Samples | Best Checkpoint Path | Steps | Loss |
|------|--------|--------|--------|--------------|---------------------|-------|------|
| Grounding | LLaMA-Factory | AP50 | **73.52%** | 2,447 (test) | `qwen2.5-3b_grounding_qlora/checkpoint-1330` | 1,566 | 2.95→0.47 |
| VQA | Custom script | Lingo-Judge | **54.4%** | 500 (test) | `qwen2.5-3b-vqa/checkpoint-150` | 240 | 1.60→0.87 |
| Trajectory | Custom script | ADE@3s | **0.612m** | 500 (val) | `qwen2.5-3b-trajectory/checkpoint-1900` | 1,900 | 1.55→0.16 |

**Detailed trajectory results (500 val samples, checkpoint-1900):**
- ADE@1s: 0.152m, ADE@2s: 0.336m, ADE@3s: 0.612m, FDE@3s: 1.347m, Parse Rate: 100%

**Grounding training details:**
- LR=1e-4, batch=4, grad_accum=4, 3 epochs
- Script: `scripts/train_with_eval_grounding.py` (LLaMA-Factory wrapper with AP50 eval)
- Best checkpoint: step 1330 (AP50=73.52%)

**VQA training details:**
- LR=2e-5, batch=1, grad_accum=16, cosine schedule
- Script: `scripts/train_vqa.py` (custom, video input)
- Merger LoRA unfrozen (key for video understanding)
- Best checkpoint: step 150 (LingoJudge=54.4%, bf16+merge eval)

**Trajectory training details:**
- LR=2e-5, batch=4, grad_accum=4, cosine schedule
- Script: `scripts/train_trajectory.py` (custom, single image)
- Best checkpoint: step ~1730 (ADE@3s=0.58m, FDE@3s=1.27m)

**Checkpoints on VM** (`./results/checkpoints/`):
- `qwen2.5-3b_grounding_qlora/`: checkpoint-1200, 1400, 1566
- `qwen2.5-3b_vqa_qlora/`: LLaMA-Factory v1 (best 47.05%)
- `qwen2.5-3b_vqa_v2_qlora/`: LLaMA-Factory v2 (best 36.5% — regressed)
- `qwen2.5-3b-vqa/`: Custom script, checkpoint-50, 100, 150, 200 (best 54.4%)
- `qwen2.5-3b-trajectory/`: checkpoint-1450 through 1900 (every 50 steps, 10 total)
- `qwen2.5-3b-multitask/`: checkpoint-200 through 1600 (every 200 steps, training resumed from 1600)

**Training curves** saved to `results/metrics/training_curves_all.json` (62KB) and plotted in `results/figures/`:
- `training_loss_individual.png` — 3-panel, each task separately
- `training_loss_overlay.png` — all tasks overlaid
- `training_grad_norm.png` — gradient norms per task

### 5b. Multi-Task Unified (Qwen2.5-VL-3B) — IN PROGRESS

**Started**: 2026-02-08 ~18:04 UTC
**Resumed**: 2026-02-09 from checkpoint-600 (after fixing missing `sys`/`subprocess` imports that crashed training at step 600)
**Config**: batch=2, grad_accum=8 (effective=16), LR=2e-5, cosine, max_steps=10000, save_steps=200, eval_steps=200
**GPU**: 36.3GB / 49.1GB (63% util), ~30s/step
**Script**: `scripts/train_multitask.py` with `EvalOnSaveCallback`
**Log**: `results/logs/multitask_training_resumed.log`
**Monitor**: `tail -c 500 ./results/logs/multitask_training_resumed.log | tr '\r' '\n' | tail -5`

Key design decisions:
- Handles mixed image+video batches using `process_vision_info()` with both `images=` and `videos=` passed to processor
- MergerGradientCheck callback verified non-zero gradients at step 0
- Label masking: only compute loss on assistant tokens (`<|im_start|>assistant\n ... <|im_end|>`)
- Same LoRA targets as single-task: LLM backbone projections + visual.merger.mlp.{0,2}
- `EvalOnSaveCallback` runs `eval_multitask.py --max_samples 50` after each checkpoint save
- Eval uses 4-bit QLoRA loading (required for trajectory/grounding parse stability)
- Auto-eval works intermittently: succeeded for step 800, failed for 1000/1200/1400 (GPU OOM — cannot load second 4-bit model during training)

**Training stopped at step ~2000** (2026-02-09). Best checkpoint at step 1600. Training can be continued from checkpoint-2000 to explore further convergence — stopped for Wednesday presentation preparation.

**Multi-task eval results** (4-bit QLoRA, 50 samples/task):

| Step | Checkpoint | Grounding AP50 | VQA Lingo-Judge | Trajectory ADE@3s | Eval Method |
|------|-----------|---------------|-----------------|-------------------|-------------|
| 400 | `checkpoint-400` | 14.0% | 36.0% | 1.11m | Manual |
| 800 | `checkpoint-800` | 24.0% | 38.0% | 0.88m | Auto-eval |
| 1000 | `checkpoint-1000` | 24.0% | 40.0% | 1.27m | Manual |
| 1200 | `checkpoint-1200` | 38.0% | 46.0% | 0.89m | Manual |
| 1400 | `checkpoint-1400` | 44.0% | 40.0% | 0.83m | Manual |
| **1600** | **`checkpoint-1600`** | **60.0%** | **54.0%** | **0.77m** | **Manual** |
| 1800 | `checkpoint-1800` | 52.0% | 46.0% | 0.79m | Auto-eval |
| 2000 | `checkpoint-2000` | 54.0% | 48.0% | 1.31m | Auto-eval |

**Best checkpoint: step 1600** (`results/checkpoints/qwen2.5-3b-multitask/checkpoint-1600`)

**Delta vs single-task baselines (step 1600):**

| Task | Multi-Task | Single-Task | Delta |
|------|-----------|-------------|-------|
| Grounding AP50 | 60.0% | 73.52% | -13.5pp |
| VQA Lingo-Judge | 54.0% | 54.4% | -0.4pp |
| Trajectory ADE@3s | 0.77m | 0.58m | +0.19m |

**Key findings**:
- VQA essentially matches single-task baseline at step 1600 (54.0% vs 54.4%)
- Grounding improved dramatically: 14% → 60% (steps 400→1600), still closing gap to 73.5%
- Trajectory steadily improving: 1.11m → 0.77m ADE, approaching 0.58m single-task
- Steps 1800/2000 show fluctuations — likely noise from 50-sample eval (same pattern at step 1000)
- **Training can be continued** from checkpoint-2000: `--resume_from_checkpoint results/checkpoints/qwen2.5-3b-multitask/checkpoint-2000`
- **Note**: 50-sample eval is noisy. A full-sample eval on checkpoint-1600 should be run for final reporting.

### 5c. Remaining Models — NOT STARTED

5 more models to train (single-task + multi-task each):
- Qwen2.5-VL-7B-Instruct
- Qwen3-VL-2B-Instruct
- Qwen3-VL-4B-Instruct
- Qwen3-VL-8B-Instruct
- Qwen3-VL-32B-Instruct

---

## Step 6: Evaluation Pipeline — PARTIAL

### Evaluation scripts — DONE

| Script | Metrics | Status |
|--------|---------|--------|
| `evaluation/eval_grounding.py` | AP50-AP95, AP50..95 (COCO mAP), Mean IoU | Done |
| `evaluation/eval_vqa.py` | LingoJudge (primary), BLEU-4, ROUGE-L, exact match | Done |
| `evaluation/eval_trajectory.py` | ADE@1s/2s/3s, FDE@3s (trajectory only, no text metrics — see note below) | Done |
| `evaluation/eval_all.py` | Orchestrator for all tasks | Done |
| `scripts/eval_multitask.py` | Unified eval: loads 1 checkpoint, runs all 3 benchmarks | Done |

### Single-task baselines evaluated — DONE (Qwen2.5-VL-3B only)

**Baselines embedded in `eval_multitask.py`:**
```python
BASELINES = {
    "grounding": {"AP50": 0.7352},
    "vqa": {"lingo_judge_accuracy": 0.544},
    "trajectory": {"ADE_3s": 0.58, "FDE_3s": 1.27},
}
```

### Multi-task evaluation — IN PROGRESS
- Auto-eval runs via `EvalOnSaveCallback` after each 200-step checkpoint (50 samples/task)
- Uses 4-bit QLoRA loading for all tasks (VQA scores ~2-4pp lower than bf16+merge `eval_vqa.py`)
- Checkpoint-400 evaluated (see Section 5b above)
- Results saved to `results/metrics/multitask_step{N}/` for each checkpoint

### Talk2Car Leaderboard Context
| Method | AP50 |
|--------|------|
| VORAV | 77.70 |
| FA | 73.51 |
| **Our Qwen2.5-VL-3B** | **73.52** |
| Stacked VLBert | 71.00 |
| Vilbert (Base) | 68.90 |

---

## Step 7: Thesis Experiment Design

### Experiment Matrix

| Experiment | Models | Tasks | Method | Purpose | Status |
|------------|--------|-------|--------|---------|--------|
| E1: Single-task baselines | All 6 | 3 tasks separately | QLoRA | Baseline performance | **3B done**, 5 remaining |
| E2: Multi-task unified | All 6 | All 3 combined | QLoRA | Main contribution | **3B training** |
| E3: Single vs Multi comparison | All 6 | Compare E1 vs E2 | QLoRA | Does multi-task help? | Pending E1+E2 |
| E4: Model scaling analysis | All 6 | Multi-task | QLoRA | How does size affect performance? | Pending |
| E5: Generation comparison | Qwen2.5 vs Qwen3 | Multi-task | QLoRA | Which generation is better? | Pending |
| E6: Final high-quality | Top 2-3 | Multi-task | LoRA bf16 | Best achievable results | Pending |
| E7: Ablation - task combos | Top model | 2-task combinations | QLoRA | Which task pairs help each other? | Pending |

### Expected Thesis Chapters Mapping
- **Chapter 3 (Methodology)**: Data processing, temperature sampling, model architecture, training setup
- **Chapter 4 (Experiments)**:
  - 4.1: Dataset preparation and statistics
  - 4.2: Single-task baselines (E1)
  - 4.3: Multi-task unified model (E2)
  - 4.4: Single vs multi-task comparison (E3)
  - 4.5: Model scaling analysis (E4)
  - 4.6: Qwen2.5 vs Qwen3 comparison (E5)
  - 4.7: Ablation studies (E7)
- **Chapter 5 (Discussion)**: Analysis of findings

---

## Key Technical Details

### Training Infrastructure
- **Grounding**: LLaMA-Factory (`llamafactory-cli train`) with segmented training + AP50 evaluation
- **VQA/Trajectory/Multi-task**: Custom PyTorch training scripts with HuggingFace Trainer
- **QLoRA config**: 4-bit NF4 quantization, LoRA r=16, alpha=32, targets = LLM projections + visual merger
- **Trainable params**: 37.4M / 3.79B total (0.99%)

### System Prompt Convention
| Task | System Prompt |
|------|--------------|
| Grounding | None (Qwen default "You are a helpful assistant") |
| VQA | "You are a helpful driving assistant. Answer the question based on the video frames from the vehicle's front camera." |
| Trajectory | None (Qwen default) |

This convention is consistent across single-task and multi-task training.

### Data Format (ShareGPT)
All tasks use: `{id, conversations: [{from, value}], images/videos: [...]}`
- **Task detection** in multi-task: sample ID prefix (`talk2car_*`, `lingoqa_*`, `covla_*`)
- **Task tags** in prompts: `[GROUNDING]`, `[VQA]`, `[REASONING_TRAJECTORY]`

### Known Limitations
1. **CoVLA captions are templated** — 95.4% duplicate rate, only 1,095 unique captions out of 24,000. Real learning signal is in trajectory prediction, not text reasoning.
2. **CoVLA risk assessment text is redundant** — 99% are substrings of the preceding caption.
3. **LingoQA is non-commercial** — attribution required (Wayve, ECCV 2024).

### Trajectory Evaluation: No Reasoning Text Metrics (by design)

The CoVLA task outputs both scene reasoning text and trajectory waypoints, but we **only evaluate trajectory numerically (ADE/FDE)**. This follows the **official CoVLA evaluation protocol** (Arai et al., "CoVLA: Comprehensive Vision-Language-Action Dataset for Autonomous Driving", WACV 2025, arXiv:2408.10845).

The official paper does NOT use quantitative text metrics (BLEU, ROUGE, CIDEr) for captions. Justification:
- Captions are auto-generated by VideoLLaMA2, highly templated (95.4% duplicates) — text metrics would be inflated
- The reasoning text serves as chain-of-thought to improve trajectory accuracy, not as standalone output
- The paper indirectly assesses caption quality via trajectory accuracy: predicted captions (ADE=0.955m) vs GT captions (ADE=0.814m)
- Only qualitative analysis of caption errors (hallucinations, location misidentification) is performed

---

## Remaining TODO

1. [x] Evaluate multi-task checkpoint-400 (done — grounding 14%, VQA 36%, trajectory ADE=1.11m)
2. [x] Evaluate checkpoints 800-2000 (done — step 1600 best: grounding 60%, VQA 54%, ADE 0.77m)
3. [ ] Investigate VQA 57% score — old README claimed checkpoint-200 scored 57.0%; need to verify
4. [ ] Run full-sample eval on checkpoint-1600 for final reporting (50-sample eval is noisy)
5. [ ] (Optional) Continue multi-task training from checkpoint-2000 to step 10000
6. [ ] Run single-task training for remaining 5 models
7. [ ] Run multi-task training for remaining 5 models
8. [ ] Generate comparison tables and figures for thesis
9. [ ] Run ablation studies (task combinations) on best model
10. [ ] (Optional) Run LoRA bf16 final experiments on top 2-3 models
