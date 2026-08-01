# VQA Results Summary

**Last Updated**: January 25, 2026

---

## Results Overview

| Model | Checkpoint | LingoJudge Score | Status |
|-------|------------|------------------|--------|
| **LingoQA Paper** | - | **60.8%** | Baseline target |
| Qwen2.5-VL-3B | Step 200 | **56.2%** | Best current result |
| Qwen2.5-VL-7B | Step 1000 | 54.6% | Training paused |
| Qwen2.5-VL-7B | Step 500 | 54.2% | - |

---

## Model Comparison

### 3B Model (Plan B - Recommended)
- **Score**: 56.2%
- **Gap to baseline**: -4.6%
- **Training time**: ~1.3 hours to step 200
- **Status**: Complete, ready to use

### 7B Model (Experimental)
- **Best Score**: 54.6% (step 1000)
- **Gap to baseline**: -6.2%
- **Training time**: ~11 hours to step 1000
- **Status**: Paused, can resume

---

## Key Configuration Differences

| Setting | 3B | 7B |
|---------|----|----|
| Learning Rate | 2e-5 | 1e-5 |
| LoRA Rank | 16 | 16 |
| Max Grad Norm | 1.0 | 0.5 |
| Batch Size | 4×4=16 | 2×8=16 |
| Clip Sampling | No | Yes |
| Best Checkpoint | Step 200 | Step 1000 |

---

## File Locations

### 3B Model
- Script: `tasks/vqa/train_3b_combined.py`
- Dataset: `tasks/vqa/dataset_lingoqa_3b.py`
- Eval: `tasks/vqa/eval_3b.py`

### 7B Model
- Script: `tasks/vqa/train_7b_fixed.py`
- Dataset: `tasks/vqa/dataset_lingoqa_7b_clip_sampled.py`
- Eval: `tasks/vqa/eval_7b.py`
- Checkpoints: `/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/`
- Log: `/extra-volume-300gb/models/train_7b_v1.log`

### Documentation
- Experiment Log: `tasks/vqa/EXPERIMENT_LOG_7B_V1.md`
- Methodology & Citations: `tasks/vqa/METHODOLOGY_VQA_VERBOSITY.md`

---

## Next Steps Options

1. **Use 3B (56.2%)** - Best available result
2. **Resume 7B training** - May improve with more steps
3. **Try 7B with 3B settings** - Higher learning rate, no clip sampling
4. **Evaluate intermediate checkpoints** - Find optimal stopping point

---

## Quick Commands

### Evaluate 7B checkpoint
```bash
cd /home/ubuntu/vlm-autonomous-mobility
source ~/miniconda3-persistent/etc/profile.d/conda.sh
conda activate vlm-mobility

python tasks/vqa/eval_7b.py \
    --adapter /extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/checkpoint-1000 \
    --seed 42

python tasks/vqa/evaluate.py --predictions_path predictions_7b.csv
```

### Resume 7B training
```bash
nohup python tasks/vqa/train_7b_fixed.py \
    --output_dir "/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1" \
    --resume_from_checkpoint /extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1/checkpoint-1000 \
    --max_steps 26000 \
    > /extra-volume-300gb/models/train_7b_v1_resumed.log 2>&1 &
```
