# Cleanup Guide for GitHub Push

**Purpose:** Identify which files to keep for 3B vs 7B comparison and TempRMOT baseline reproduction.
**Last Updated:** January 25, 2025

---

## IMPORTANT: Dataset & Protocol Fixes (January 25, 2025)

### Issues Fixed
1. **Dataset Split**: Now uses official TempRMOT split (Test: 0005, 0011, 0013, 0019)
2. **Training Frames**: 7B V2 now trains with 5 frames (matching TempRMOT protocol)

### Caveat
The 3B V2 results below (49.75% HOTA) were evaluated on a **different test set** than TempRMOT.
For fair comparison, 7B V2 is being re-trained with the correct protocol.

---

## Thesis Comparison: 3 Models

| Model | Best Checkpoint | HOTA | DetA | AssA | Notes |
|-------|-----------------|------|------|------|-------|
| **TempRMOT (Baseline)** | - | 35.04% | 22.97% | 53.58% | Official baseline |
| **Qwen2.5-VL-7B V1** | checkpoint-200 | 39.94% | 22.24% | 71.72% | Wrong protocol |
| **Qwen2.5-VL-3B V2** | checkpoint-700 | **49.75%** | **28.25%** | **87.60%** | Wrong test set |
| **Qwen2.5-VL-7B V2** | (training) | TBD | TBD | TBD | Correct protocol |

---

## Checkpoint Locations

### 3B Model (V2 - Best Results)
```
/extra-volume-300gb/models/qwen25vl-3b-tracking-v2/
├── checkpoint-700/    <-- BEST (49.75% HOTA)
└── checkpoint-{100-1000}/
```

### 7B Model
```
/data/checkpoints/qwen25vl-rmot-multiobject/
├── checkpoint-200/    <-- BEST (39.94% HOTA)
└── checkpoint-{100,300,400}/
```

### TempRMOT Baseline
```
/home/ubuntu/TempRMOT/
```

**Note:** Mount 300GB volume first: `sudo mount /dev/vde /extra-volume-300gb`

---

## ESSENTIAL FILES (Keep All of These)

### Core Files (Both 3B and 7B)

| File | Purpose |
|------|---------|
| `__init__.py` | Package init |
| `config.py` | Configuration settings |
| `model.py` | Model architecture |

### 7B Training & Evaluation

| File | Purpose |
|------|---------|
| `train.py` | 7B training script |
| `train_fixed.py` | 7B training with fixes |
| `dataset.py` | Original dataset |
| `dataset_fixed.py` | Fixed multi-object dataset |
| `utils.py` | 7B utilities (original HOTA) |
| `evaluate.py` | 7B evaluation |

### 3B Training & Evaluation

| File | Purpose |
|------|---------|
| `train_3b_v2.py` | 3B training script (V2 - USE THIS) |
| `train_3b.py` | 3B training V1 (for comparison) |
| `dataset_3b.py` | 3B dataset loader |
| `eval_3b_official_hota.py` | 3B evaluation with correct HOTA |
| `utils_3b.py` | Corrected HOTA metrics |

### Visualization & Inference

| File | Purpose |
|------|---------|
| `create_demo_video_3b.py` | Generate demo videos |
| `visualize_tracking.py` | General visualization |
| `inference.py` | Inference code |

### Documentation

| File | Purpose |
|------|---------|
| `3B_MODEL_RESULTS_AND_DOCUMENTATION.md` | Complete 3B documentation |
| `SESSION_NOTES_3B_TRAINING.md` | Session notes |
| `TRAINING_STATUS.txt` | Quick status |
| `CLEANUP_GUIDE_FOR_GITHUB.md` | This file |
| `ANALYSIS_3B_VS_7B_COMPARISON.md` | 3B vs 7B analysis |
| `THESIS_KEY_FINDING_FRAME_ADVANTAGE.md` | **KEY FINDING: VLM frame count advantage** |

---

## FILES TO REMOVE (Debug/Test Files)

These are temporary debug and test files that can be safely removed:

```bash
cd /home/ubuntu/vlm-autonomous-mobility/tasks/object_tracking

# Debug files
rm -f debug_3b_vs_7b.py
rm -f debug_checkpoint50_detailed_outputs.py
rm -f debug_checkpoint50_generation.py
rm -f debug_model_output.py
rm -f debug_tracking_label_masking.py

# Test files
rm -f test_checkpoint100_generation.py
rm -f test_dataset.py
rm -f test_dataset_loading.py
rm -f test_fixed_dataset.py
rm -f train_test.py

# Old demo files (specific to sequences)
rm -f demo_sequence_0012.py
rm -f demo_sequence_0015_checkpoint300_full.py
rm -f demo_sequence_0015_validation.py
rm -f demo_subset_for_tracking.py

# Old/duplicate eval files
rm -f eval_50samples.py
rm -f eval_all_checkpoints_deterministic.py
rm -f eval_checkpoint200_hota.py
rm -f eval_checkpoint300_hota.py
rm -f eval_checkpoint400_hota.py
rm -f eval_official_hota.py
rm -f eval_quick.py
rm -f eval_3b_tracking.py
rm -f evaluate_checkpoints.py

# Old documentation (replaced by new docs)
rm -f CHECKPOINT50_BUG_ANALYSIS.md
rm -f IMPROVEMENT_PLAN.md
rm -f README_3B_TRAINING.md
rm -f SUMMARY.md
```

---

## Final Directory Structure (After Cleanup)

```
tasks/object_tracking/
│
├── # Core
├── __init__.py
├── config.py
├── model.py
│
├── # 7B Model
├── train.py                 # 7B training
├── train_fixed.py           # 7B training (fixed)
├── dataset.py               # Original dataset
├── dataset_fixed.py         # Multi-object dataset
├── utils.py                 # 7B utilities
├── evaluate.py              # 7B evaluation
│
├── # 3B Model
├── train_3b.py              # 3B training V1 (deprecated)
├── train_3b_v2.py           # 3B training V2 (USE THIS - supports --train_frames 5 or 8)
├── dataset_3b.py            # 3B dataset
├── eval_3b_official_hota.py # 3B evaluation (correct HOTA)
├── utils_3b.py              # Corrected HOTA
│
├── # Visualization
├── create_demo_video_3b.py
├── visualize_tracking.py
├── inference.py
│
├── # Documentation
├── 3B_MODEL_RESULTS_AND_DOCUMENTATION.md
├── SESSION_NOTES_3B_TRAINING.md
├── TRAINING_STATUS.txt
└── CLEANUP_GUIDE_FOR_GITHUB.md
```

**Total: 19 files** (down from ~45)

---

## Commands for Your Supervisor

### Setup Environment
```bash
cd /home/ubuntu/vlm-autonomous-mobility
source ~/miniconda3-persistent/etc/profile.d/conda.sh
conda activate vlm-mobility

# Mount storage for checkpoints
sudo mount /dev/vde /extra-volume-300gb
```

### Evaluate 3B Model
```bash
# FULL test set evaluation (862 samples - DEFAULT, same as TempRMOT official)
python tasks/object_tracking/eval_3b_official_hota.py \
    --checkpoint /extra-volume-300gb/models/qwen25vl-3b-tracking-5f/checkpoint-XXX \
    --num_frames 8

# Quick evaluation for debugging (50 samples)
python tasks/object_tracking/eval_3b_official_hota.py \
    --checkpoint /extra-volume-300gb/models/qwen25vl-3b-tracking-5f/checkpoint-XXX \
    --num_frames 8 \
    --num_samples 50
```

### Evaluate 7B Model
```bash
# FULL test set evaluation (862 samples - DEFAULT, same as TempRMOT official)
python tasks/object_tracking/eval_7b_official_hota.py \
    --checkpoint /extra-volume-300gb/models/qwen25vl-7b-tracking-v2/checkpoint-XXX \
    --num_frames 8

# Quick evaluation for debugging (50 samples)
python tasks/object_tracking/eval_7b_official_hota.py \
    --checkpoint /extra-volume-300gb/models/qwen25vl-7b-tracking-v2/checkpoint-XXX \
    --num_frames 8 \
    --num_samples 50
```

### Train 3B - Fair Comparison (5 train frames, matching TempRMOT)
```bash
python tasks/object_tracking/train_3b_v2.py --train_frames 5
# Output: /extra-volume-300gb/models/qwen25vl-3b-tracking-5f/
```

### Train 3B - VLM Advantage (8 train frames)
```bash
python tasks/object_tracking/train_3b_v2.py --train_frames 8
# Output: /extra-volume-300gb/models/qwen25vl-3b-tracking-8f/
```

### Train 7B - Fair Comparison (5 train frames)
```bash
python tasks/object_tracking/train_7b_v2.py
# Output: /extra-volume-300gb/models/qwen25vl-7b-tracking-v2/
```

---

## Thesis Results Summary

### Main Comparison Table

| Model | Size | HOTA | DetA | AssA | vs Baseline |
|-------|------|------|------|------|-------------|
| TempRMOT | - | 35.04% | 22.97% | 53.58% | - |
| Qwen2.5-VL-7B | 7B | 39.94% | 22.24% | 71.72% | +4.90% |
| **Qwen2.5-VL-3B** | **3B** | **49.75%** | **28.25%** | **87.60%** | **+14.71%** |

### Key Findings

1. **Both VLM models beat the baseline**
   - 7B: +4.90% HOTA
   - 3B: +14.71% HOTA

2. **Smaller 3B model outperforms 7B**
   - Better training configuration (8 frames, larger LoRA)
   - More training epochs (5 vs ~3)

3. **Association accuracy is the key advantage**
   - VLMs maintain object identity much better
   - 3B: 87.60% AssA vs baseline: 53.58% AssA

4. **Detection accuracy improved significantly in 3B**
   - 3B: 28.25% DetA vs 7B: 22.24% DetA

---

## Notes on Fair Comparison

### 7B Model Caveat
The 7B model was evaluated with **3 frames** during training, which doesn't match the TempRMOT evaluation protocol (8 frames). This makes direct comparison less fair.

### 3B Model (Fair)
The 3B V2 model was trained AND evaluated with **8 frames**, matching TempRMOT's evaluation protocol exactly.

For thesis, recommend:
- Present 3B as main result (fair comparison)
- Show 7B as additional evidence that VLMs work for tracking
- Note the evaluation protocol difference
