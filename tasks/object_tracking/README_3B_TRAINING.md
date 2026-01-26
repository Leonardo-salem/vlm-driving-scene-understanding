# Qwen2.5-VL-3B Object Tracking Training

**Last Updated:** 2026-01-22 02:25 UTC
**Status:** Training in progress

---

## Overview

This document tracks the training of Qwen2.5-VL-3B for multi-object tracking on Refer-KITTI-V2 dataset, following the **Fair Evaluation Protocol** to match TempRMOT baseline settings for thesis comparison.

---

## Quick Status Check Commands

```bash
# Check if training is running
ps aux | grep train_3b.py

# Check GPU usage
nvidia-smi

# Check training logs
tail -50 /tmp/claude/-home-ubuntu/tasks/b831e66.output

# Check saved checkpoints
ls -la /extra-volume-300gb/models/qwen25vl-3b-tracking/

# Check disk space
df -h /extra-volume-300gb
```

---

## Baseline Comparison (TempRMOT)

From `/home/ubuntu/TempRMOT/configs/`:

| Setting | TempRMOT Training | TempRMOT Testing | Our 3B Training | Our 3B Evaluation |
|---------|-------------------|------------------|-----------------|-------------------|
| num_frames (hist_len) | 5 | 8 | **5** | **8** |
| Learning rate | 1e-4 | - | 2e-5 | - |
| Epochs | 60 | - | 3 | - |

### Baseline Results to Beat

| Model | HOTA | DetA | AssA | LocA |
|-------|------|------|------|------|
| **TempRMOT (Refer-KITTI-V2)** | **35.04%** | 22.97% | 53.58% | 90.07% |
| Qwen2.5-VL-7B (ours, checkpoint-200) | **39.94%** | 22.24% | 71.72% | - |
| Qwen2.5-VL-3B (ours) | TBD | TBD | TBD | - |

---

## Current Training Configuration

**File:** `train_3b.py`

```python
# Model
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
output_dir = "/extra-volume-300gb/models/qwen25vl-3b-tracking"

# Fair comparison settings (matching TempRMOT)
num_frames = 5  # Match TempRMOT training (hist_len=5)

# Anti-overfitting settings (learned from 7B overfitting at step 200)
learning_rate = 2e-5      # Lower than 7B's 1e-4
weight_decay = 0.01       # L2 regularization
warmup_ratio = 0.03       # 3% warmup
lora_dropout = 0.1        # Higher dropout (7B used 0.05)
lora_r = 16               # LoRA rank
lora_alpha = 32           # Alpha = 2x rank

# Training
num_train_epochs = 3
gradient_accumulation_steps = 8
save_steps = 100
eval_steps = 100
save_total_limit = 10
```

---

## Files Created/Modified

### New Files for 3B Training

| File | Purpose |
|------|---------|
| `train_3b.py` | Main training script with fair evaluation settings |
| `dataset_3b.py` | Dataset wrapper with `num_frames_override` support |
| `eval_3b_tracking.py` | Evaluation script using 8 frames (matching baseline testing) |
| `README_3B_TRAINING.md` | This documentation file |

### Existing Files (NOT modified)

| File | Purpose |
|------|---------|
| `config.py` | Base configuration (num_frames=3 for 7B) |
| `dataset_fixed.py` | Original dataset with multi-object support |
| `utils.py` | TrackingTrainer, HOTA metrics, IoU computation |
| `train.py` | 7B training script |

---

## Training Progress

### Current Run (Started: 2026-01-22 02:19 UTC)

- **Total Steps:** 2,670 (3 epochs x 7,120 samples / 8 accumulation)
- **Checkpoint Location:** `/extra-volume-300gb/models/qwen25vl-3b-tracking/`
- **Log Location:** `/tmp/claude/-home-ubuntu/tasks/b831e66.output`

### Expected Checkpoints

| Checkpoint | Step | Expected Time |
|------------|------|---------------|
| checkpoint-100 | 100 | ~50 min |
| checkpoint-200 | 200 | ~1.5 hr |
| checkpoint-300 | 300 | ~2.5 hr |
| ... | ... | ... |
| checkpoint-2600 | 2600 | ~21 hr |

---

## How to Resume Training

If training crashes or you need to restart:

```bash
cd /home/ubuntu/vlm-autonomous-mobility
source /home/ubuntu/miniconda3-persistent/etc/profile.d/conda.sh
conda activate vlm-mobility

# Training will auto-resume from latest checkpoint
python tasks/object_tracking/train_3b.py
```

The script automatically detects existing checkpoints in the output directory and resumes from the latest one.

---

## How to Evaluate

After training completes (or to evaluate a specific checkpoint):

```bash
cd /home/ubuntu/vlm-autonomous-mobility
source /home/ubuntu/miniconda3-persistent/etc/profile.d/conda.sh
conda activate vlm-mobility

# Evaluate with 8 frames (fair comparison with TempRMOT testing)
python tasks/object_tracking/eval_3b_tracking.py \
    --checkpoint /extra-volume-300gb/models/qwen25vl-3b-tracking/checkpoint-XXX \
    --num_frames 8 \
    --num_samples 50

# For full validation set
python tasks/object_tracking/eval_3b_tracking.py \
    --checkpoint /extra-volume-300gb/models/qwen25vl-3b-tracking/checkpoint-XXX \
    --num_frames 8 \
    --num_samples 1336
```

---

## Key Decisions Made

### 1. Why 5 frames for training?
- TempRMOT baseline uses `hist_len=5` for training
- Fair comparison requires matching this setting
- Previous 7B model used 3 frames but still beat baseline

### 2. Why 8 frames for evaluation?
- TempRMOT baseline uses `hist_len=8` for testing
- More temporal context improves tracking performance
- Fair comparison requires matching this setting

### 3. Why lower learning rate (2e-5)?
- 7B model showed overfitting after step 200
- Lower LR + weight decay helps prevent overfitting
- 3B model has fewer parameters, needs gentler training

### 4. Why not modify original files?
- User requested to keep original scripts unchanged
- Created new `*_3b.py` files instead
- Prevents affecting 7B model training/evaluation

---

## Dataset Information

**Refer-KITTI-V2** (Multi-Object Tracking with Language)

| Split | Samples | Videos |
|-------|---------|--------|
| Train | 7,120 | 15 |
| Val | 1,336 | 3 |
| Test | - | 3 |

**Data Paths:**
- Annotations: `/data/Refer-KITTI-V2/`
- Images: `/data/KITTI/`

---

## Troubleshooting

### Training is slow
- Check if other processes are using GPU: `nvidia-smi`
- LingoQA evaluation may be running concurrently
- Expected speed: ~10-15 sec/step when GPU is free

### Out of memory
- Reduce batch size (already at 1)
- Reduce num_frames (not recommended for fair comparison)
- Check for memory leaks with `torch.cuda.empty_cache()`

### Checkpoints not saving
- Check disk space: `df -h /extra-volume-300gb`
- Check permissions: `ls -la /extra-volume-300gb/models/`

### Training crashed
- Check logs: `tail -100 /tmp/claude/-home-ubuntu/tasks/b831e66.output`
- Simply restart - it auto-resumes from latest checkpoint

---

## Next Steps After Training

1. **Evaluate all checkpoints** to find the best one:
   ```bash
   for ckpt in 100 200 300 400 500; do
       python tasks/object_tracking/eval_3b_tracking.py \
           --checkpoint /extra-volume-300gb/models/qwen25vl-3b-tracking/checkpoint-${ckpt} \
           --num_frames 8
   done
   ```

2. **Compare with baseline:**
   - TempRMOT: 35.04% HOTA
   - 7B (ours): 39.94% HOTA
   - 3B (ours): ???

3. **Document results** for thesis

---

## Contact / Context

This training is part of a master thesis comparing VLM-based object tracking with traditional methods (TempRMOT).

**Key files for understanding the project:**
- Plan transcript: `/home/ubuntu/.claude/projects/-home-ubuntu/b23308c8-92c1-4d29-8c2a-37537b697c5c.jsonl`
- 7B training results: `/data/checkpoints/qwen25vl-rmot-multiobject/`
- TempRMOT baseline: `/home/ubuntu/TempRMOT/`
