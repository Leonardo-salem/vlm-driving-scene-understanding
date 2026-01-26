# Experiment Log: Qwen2.5-VL-7B LingoQA Training V1

**Date**: January 25, 2026
**Objective**: Fair comparison with LingoQA paper baseline (60.8%)

---

## Executive Summary

| Metric | Value |
|--------|-------|
| Best 7B Score | **54.6%** (step 1000) |
| Paper Baseline | 60.8% |
| 3B Backup Score | 56.2% (step 200) |
| Gap to Baseline | -6.2% |

**Status**: Training paused at step ~1044. Two checkpoints available for evaluation.

---

## 1. Training Configuration

### Model
- **Base Model**: `Qwen/Qwen2.5-VL-7B-Instruct`
- **Training Script**: `tasks/vqa/train_7b_fixed.py`
- **Dataset Script**: `tasks/vqa/dataset_lingoqa_7b_clip_sampled.py`

### 7B Stability Settings (vs failed previous attempt)

| Parameter | Failed Attempt | V1 (This Run) | Rationale |
|-----------|----------------|---------------|-----------|
| Learning Rate | 5e-4 | **1e-5** | 50x lower to prevent gradient explosions |
| Max Grad Norm | 1.0 | **0.5** | Stricter clipping for stability |
| Warmup Ratio | 0.03 | **0.1** | Longer warmup for 7B |
| Batch Size | 4 | **2** | Reduced for GPU memory |
| Grad Accum | 4 | **8** | Effective batch = 16 |

### LoRA Configuration

| Parameter | Value |
|-----------|-------|
| Rank (r) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, visual.merger.mlp.0, visual.merger.mlp.2 |

### Verbosity Control

| Setting | Value | Reference |
|---------|-------|-----------|
| System Prompt | "Answer the driving question briefly and directly." | [Liu et al., CVPR 2024] |
| Max Tokens (eval) | 50 | [Li et al., BLIP-2, 2023] |
| Decoding | Greedy (do_sample=False) | For reproducibility |

### Memorization Prevention (Clip-Level Sampling)

| Metric | Without Clip Sampling | With Clip Sampling |
|--------|----------------------|-------------------|
| Samples per epoch | ~413,829 | **27,999** |
| Times each clip seen/epoch | ~15-42 | **1** |

**Rationale**: LingoQA has ~15 QA pairs per video clip on average. Without clip-level sampling, the model would see the same video frames ~15 times per epoch, risking memorization.

### Resolution & Video

| Parameter | Value | Paper Value |
|-----------|-------|-------------|
| Resolution | 224×224 | 224×224 ✓ |
| Frames | 5 | 5 ✓ |
| FPS | 1.0 | 1.0 ✓ |

### Reproducibility

| Setting | Value |
|---------|-------|
| Random Seed | 42 |
| CUDNN Deterministic | True |
| CUDNN Benchmark | False |

---

## 2. Dataset Statistics

```
============================================================
CLIP-LEVEL SAMPLING ENABLED
============================================================
Total QA pairs available: 413,829
Unique video clips: 27,999
Samples per epoch (1 QA/clip): 27,999
Avg QA pairs per clip: 14.8
Memorization prevention: Each clip seen only 1x per epoch
============================================================
```

| Dataset | QA Pairs | Clips | QA/Clip |
|---------|----------|-------|---------|
| Scenery | 148,506 | 3,508 | ~42 |
| Action | 265,323 | 24,491 | ~11 |
| **Combined** | **413,829** | **27,999** | **~15** |

---

## 3. Training Progress

### Timeline
- **Started**: Jan 25, 2026 02:10 UTC
- **Stopped**: Jan 25, 2026 ~13:15 UTC (for evaluation)
- **Duration**: ~11 hours
- **Steps Completed**: ~1,044 / 26,000

### Training Speed
- ~38-42 seconds per step
- Estimated full training time: ~11.5 days

### Checkpoints Saved

| Checkpoint | Step | Time Saved |
|------------|------|------------|
| checkpoint-500 | 500 | Jan 25, 07:30 |
| checkpoint-1000 | 1000 | Jan 25, 12:47 |

### GPU Usage
- **GPU**: NVIDIA L40 (49GB)
- **Memory Used**: ~41GB during training
- **Utilization**: ~100%

---

## 4. Evaluation Results

### LingoJudge Scores

| Checkpoint | Score | Δ from Previous |
|------------|-------|-----------------|
| Step 500 | 54.2% | - |
| Step 1000 | 54.6% | +0.4% |

### Comparison with Baselines

| Model | Score | Notes |
|-------|-------|-------|
| **LingoQA Paper** | **60.8%** | Target baseline |
| 3B (step 200) | 56.2% | Current best (Plan B) |
| 7B (step 500) | 54.2% | This experiment |
| 7B (step 1000) | 54.6% | This experiment |

### Sample Predictions (Step 1000)

```
Question: Is the traffic light red?
Generated: "Yes, I can see that it's red."

Question: What is the current action?
Generated: "accelerate to overtake on the left, because it's safe..."
```

---

## 5. Files & Locations

### Training Artifacts

| File | Location |
|------|----------|
| Training Log | `/extra-volume-300gb/models/train_7b_v1.log` |
| Config JSON | `/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/training_config.json` |
| Checkpoint 500 | `/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/checkpoint-500/` |
| Checkpoint 1000 | `/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/checkpoint-1000/` |

### Predictions

| File | Location |
|------|----------|
| Step 500 predictions | `/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/predictions_step500.csv` |
| Step 1000 predictions | `/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/predictions_step1000.csv` |

### Scripts

| Script | Purpose |
|--------|---------|
| `train_7b_fixed.py` | 7B training with stability fixes |
| `eval_7b.py` | 7B evaluation with 224×224 resolution |
| `dataset_lingoqa_7b_clip_sampled.py` | Clip-level sampling dataset |
| `METHODOLOGY_VQA_VERBOSITY.md` | Citations for thesis |

---

## 6. Commands to Resume/Evaluate

### Resume Training

```bash
cd /home/ubuntu/vlm-autonomous-mobility
source ~/miniconda3-persistent/etc/profile.d/conda.sh
conda activate vlm-mobility

nohup python tasks/vqa/train_7b_fixed.py \
    --output_dir "/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1" \
    --max_steps 26000 \
    --seed 42 \
    --save_steps 500 \
    --resume_from_checkpoint /extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/checkpoint-1000 \
    > /extra-volume-300gb/models/train_7b_v1_resumed.log 2>&1 &
```

### Evaluate a Checkpoint

```bash
# Generate predictions
python tasks/vqa/eval_7b.py \
    --adapter /extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/checkpoint-XXX \
    --pred_csv predictions_stepXXX.csv \
    --seed 42

# Score with LingoJudge
python tasks/vqa/evaluate.py --predictions_path predictions_stepXXX.csv
```

### Check Training Log

```bash
tail -50 /extra-volume-300gb/models/train_7b_v1.log
```

---

## 7. Analysis & Next Steps

### Why 7B < 3B?

Possible reasons:
1. **Insufficient training**: Only ~1000 steps completed (vs 26000 planned)
2. **Learning rate too low**: 1e-5 may be too conservative for 7B with LoRA
3. **Clip-level sampling effect**: Reduced data per epoch might need more epochs
4. **Different optimal checkpoint**: 3B peaked at step 200, 7B might need different timing

### Options for Next Steps

#### Option A: Continue 7B Training
- Resume from checkpoint-1000
- Let it run to step 2000, 5000, or full 26000
- Evaluate checkpoints to find optimal stopping point

#### Option B: Try Different 7B Hyperparameters
- Increase learning rate to 2e-5 or 5e-5
- Increase LoRA rank to 32
- Match 3B settings more closely

#### Option C: Use 3B Result (Plan B)
- 3B achieved 56.2% at step 200
- Already closer to paper baseline (60.8%)
- Faster training and inference

#### Option D: Evaluate Intermediate Steps
- There might be better checkpoints between 500 and 1000
- Could evaluate step 750 if available (would need to resume and save)

### Recommended Path

1. **First**: Try evaluating more 7B checkpoints as training continues
2. **If 7B doesn't improve**: Fall back to 3B (56.2%)
3. **For thesis**: Document both approaches, explain trade-offs

---

## 8. Citations for Thesis

```bibtex
@inproceedings{marcu2024lingoqa,
  title={LingoQA: Visual Question Answering for Autonomous Driving},
  author={Marcu, Ana-Maria and Chen, Long and others},
  booktitle={European Conference on Computer Vision},
  year={2024}
}

@inproceedings{liu2024improved,
  title={Improved Baselines with Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Li, Yuheng and Lee, Yong Jae},
  booktitle={CVPR},
  year={2024}
}
```

See `METHODOLOGY_VQA_VERBOSITY.md` for full citation list.

---

## 9. Experiment Metadata

| Field | Value |
|-------|-------|
| Experiment ID | 7b-lingoqa-v1 |
| Date | 2026-01-25 |
| GPU | NVIDIA L40 (49GB) |
| Framework | PyTorch 2.8.0, Transformers 4.57.1, PEFT 0.17.1 |
| Seed | 42 |
| Status | Paused for evaluation |
