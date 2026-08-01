# VQA Training Investigation Report

**Date:** January 21, 2025
**Task:** Investigate potential overfitting in LingoQA VQA fine-tuning

## Executive Summary

This investigation examines the training dynamics and potential overfitting issues in VQA (Visual Question Answering) fine-tuning experiments using Qwen2.5-VL models on the LingoQA dataset.

---

## 1. Critical Issues Identified

### 1.1 Data Leakage - Same Image Appears 60+ Times

**File:** `dataset_lingoqa.py`

The LingoQA dataset structure causes significant data leakage:
- **Total samples:** 148,506
- **Unique images:** ~3,500 (estimated)
- **Questions per image:** ~40-65 different questions

**Impact:**
- Model sees the same image many times with different questions during training
- Can cause memorization of image features rather than learning QA reasoning
- Training metrics may be artificially inflated
- "Learning" appearance may actually be overfitting to specific images

### 1.2 Training Instability from High Learning Rate

**Analysis of 7B Training (checkpoint-1900):**

| Metric | Value |
|--------|-------|
| Starting Loss | 6.49 |
| Final Loss | 3.46 |
| Minimum Loss | 3.09 |
| Maximum Loss | **23.87** |
| Max Gradient Norm | **205.08** |
| Avg Gradient Norm | 7.21 |

**Detected Loss Spikes:**

| Step | Loss Before | Loss After | Grad Norm |
|------|-------------|------------|-----------|
| 320 | 4.43 | 15.30 | 60.06 |

**Detected Gradient Explosions (grad_norm > 50):**

| Step | Grad Norm | Loss |
|------|-----------|------|
| 50 | 97.59 | 4.41 |
| 320 | 60.06 | 15.30 |
| 330 | 52.93 | 23.87 |
| 650 | 205.08 | 3.82 |

**Root Cause:** Learning rate of 5e-4 is too high for VLM fine-tuning (recommended: 1e-5 to 5e-5).

### 1.3 No Validation During Training

**Files:** `train_3b.py`, `train_3b_optimized.py`

Both training scripts use `eval_strategy="no"`:
- No way to detect overfitting during training
- No early stopping possible
- Loss decrease alone doesn't indicate generalization

### 1.4 Missing Regularization

- No weight decay configured
- Minimal dropout (lora_dropout=0.1)
- Gradient clipping doesn't prevent all spikes

### 1.5 Evaluation Metric Concerns

**File:** `evaluate.py`

LingoJudge is a TEXT-ONLY classifier:
- Does not use images when scoring answers
- May penalize semantically correct but syntactically different answers
- Uses binary threshold (score > 0.0 = correct)

---

## 2. 3B Model Training Status

### Current Configuration

| Parameter | Value |
|-----------|-------|
| Model | Qwen2.5-VL-3B-Instruct |
| Max Steps | 2000 |
| Batch Size | 4 × 4 = 16 effective |
| Learning Rate | 5e-4 |
| Checkpoint Interval | 200 steps |
| Output Directory | `/extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized/` |

### Checkpoint Evaluation Schedule

| Checkpoint | Step | Status |
|------------|------|--------|
| checkpoint-200 | 200 | Pending |
| checkpoint-400 | 400 | Pending |
| checkpoint-600 | 600 | Pending |
| checkpoint-800 | 800 | Pending |
| checkpoint-1000 | 1000 | Pending |
| checkpoint-1200 | 1200 | Pending |
| checkpoint-1400 | 1400 | Pending |
| checkpoint-1600 | 1600 | Pending |
| checkpoint-1800 | 1800 | Pending |
| checkpoint-2000 | 2000 | Pending |

---

## 3. Evaluation Pipeline

### Automated Evaluation Script

Location: `auto_evaluate_checkpoints.py`

**Usage:**
```bash
# Monitor and evaluate checkpoints as they appear
python auto_evaluate_checkpoints.py --model_dir /extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized

# Evaluate single checkpoint
python auto_evaluate_checkpoints.py --single /path/to/checkpoint-XXX
```

### Manual Evaluation Steps

1. **Generate predictions:**
   ```bash
   python eval_3b.py --adapter /path/to/checkpoint-XXX --pred_csv predictions.csv
   ```

2. **Calculate scores:**
   ```bash
   python evaluate.py --predictions_path predictions.csv
   ```

---

## 4. Expected Findings

Based on data structure analysis:

1. **Fast initial improvement:** Loss drops quickly as model learns image-question associations
2. **Plateau or degradation:** After seeing each image multiple times, model may start memorizing
3. **Train-val gap:** If memorization occurs, validation accuracy won't match low training loss

---

## 5. Comparison: 7B vs 3B

### Loss Progression (7B Model)

```
Step   Loss    Gradient Norm
----   ----    -------------
10     6.49    3.83
100    4.20    3.63
200    3.94    3.55
300    3.75    5.58
320    15.30   60.06  ← SPIKE
330    23.87   52.93  ← SPIKE
400    3.83    4.82
500    3.66    3.58
650    3.82    205.08 ← GRADIENT EXPLOSION
1000   3.73    4.37
1500   3.57    4.88
1900   3.46    5.07
```

### Key Observations

1. Training recovers from spikes but instability persists
2. Final loss (~3.5) may not reflect actual model quality
3. Need to evaluate 3B model for similar patterns

---

## 6. Recommendations

If overfitting is confirmed:

### Immediate Fixes

1. **Lower learning rate:** 1e-5 to 5e-5 instead of 5e-4
2. **Add weight decay:** 0.01-0.1
3. **Implement validation:** Add eval_strategy="steps" with eval_steps

### Structural Changes

4. **Image-level train/val split:** Ensure no image appears in both sets
5. **Early stopping:** Implement validation-based early stopping
6. **Reduce training steps:** Stop training earlier if overfitting detected

### Evaluation Improvements

7. **Multi-metric evaluation:** Don't rely solely on LingoJudge
8. **Qualitative analysis:** Manually inspect predictions on held-out images

---

## 7. Files and Locations

| Component | Path |
|-----------|------|
| Training script (3B) | `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/train_3b_optimized.py` |
| Evaluation script | `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/eval_3b.py` |
| LingoJudge scorer | `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/evaluate.py` |
| Dataset loader | `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/dataset_lingoqa.py` |
| 3B Checkpoints | `/extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized/` |
| 7B Checkpoints | `/data/lingoqa/ckpts/qwen25vl_final_alllinear/` |
| Auto-eval script | `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/auto_evaluate_checkpoints.py` |
| Analysis script | `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/analyze_training_curves.py` |

---

## 8. Monitoring Commands

```bash
# Check training progress
tail -f /extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized/training.log

# List available checkpoints
ls /extra-volume-300gb/models/qwen25vl-3b-lingoqa-optimized/

# Run training analysis
python analyze_training_curves.py

# Start automated evaluation monitoring
python auto_evaluate_checkpoints.py
```

---

## 9. Results (To Be Updated)

### 3B Evaluation Results

| Checkpoint | Loss | Score (%) | Scenery | Action | Notes |
|------------|------|-----------|---------|--------|-------|
| 200 | - | - | - | - | Pending |
| 400 | - | - | - | - | Pending |
| 600 | - | - | - | - | Pending |
| 800 | - | - | - | - | Pending |
| 1000 | - | - | - | - | Pending |
| 1200 | - | - | - | - | Pending |
| 1400 | - | - | - | - | Pending |
| 1600 | - | - | - | - | Pending |
| 1800 | - | - | - | - | Pending |
| 2000 | - | - | - | - | Pending |

---

*Report generated by automated investigation pipeline*
