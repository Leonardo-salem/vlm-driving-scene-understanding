# Implementation Plan for Improving HOTA Performance

**Created**: November 5, 2025
**Current Best**: Checkpoint-200 with 39.94% HOTA
**Target**: 42-45% HOTA
**Status**: Ready to implement after vacation

---

## Quick Reference: What to Change

### 1. Increase Number of Training Frames ⭐ **HIGHEST PRIORITY**

**File**: `tasks/object_tracking/config.py`
**Line**: 33

**Change**:
```python
# OLD:
num_frames: int = 3

# NEW:
num_frames: int = 6
```

**Why**: Model currently trained on 3 frames but demos use 6 frames. Mismatch causes low detection accuracy (DetA: 22%). Increasing to 6 frames provides better temporal context.

**Expected Impact**: +2-3% HOTA, +6-8% DetA

---

### 2. Lower Learning Rate with Scheduling

**File**: `tasks/object_tracking/config.py`
**Lines**: 22, 23

**Change**:
```python
# OLD:
learning_rate: float = 3e-5  # This is already correct in config.py
warmup_ratio: float = 0.05

# NEW (if using train_fixed.py):
# Edit train_fixed.py line 182-183
config.learning_rate = 3e-5  # Change from 1e-4
config.warmup_ratio = 0.1    # Change from 0.05 (if set)
```

**Add to training arguments**:
```python
# In train_fixed.py, add to TrainingArguments:
lr_scheduler_type="cosine",  # Gradual learning rate decay
```

**Why**: Current training uses lr=1e-4 in train_fixed.py (line 182), which is too high. Lower LR with cosine scheduling prevents overfitting (observed after checkpoint-200).

**Expected Impact**: +1-2% HOTA

---

### 3. Increase LoRA Dropout for Regularization

**File**: `tasks/object_tracking/train_fixed.py`
**Line**: 124

**Change**:
```python
# OLD:
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,  # Too low
    ...
)

# NEW:
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.1,  # Better regularization
    ...
)
```

**Why**: Higher dropout prevents overfitting to training distribution.

**Expected Impact**: +0.5-1% HOTA

---

### 4. Increase Weight Decay

**File**: `tasks/object_tracking/config.py`
**Line**: 24

**Change**:
```python
# OLD:
weight_decay: float = 0.01

# NEW:
weight_decay: float = 0.05
```

**Why**: Stronger L2 regularization helps model generalize better.

**Expected Impact**: +0.5-1% HOTA

---

### 5. More Frequent Evaluation (Catch Peak Performance)

**File**: `tasks/object_tracking/train_fixed.py`
**Lines**: 184-185

**Change**:
```python
# OLD:
config.save_steps = 100
config.eval_steps = 100

# NEW:
config.save_steps = 50
config.eval_steps = 50
```

**Why**: We missed the peak at checkpoint-200. More frequent evaluation helps identify optimal checkpoint sooner.

**Expected Impact**: Better checkpoint selection

---

## Complete Training Configuration (All Changes Combined)

Create a new file: `tasks/object_tracking/train_improved.py`

Copy `train_fixed.py` and make these changes:

```python
# Line 182-186: Update training hyperparameters
config.output_dir = "/data/checkpoints/qwen25vl-rmot-v2-improved"
config.learning_rate = 3e-5  # Lower LR
config.num_train_epochs = 5  # Fewer epochs with early stopping
config.save_steps = 50  # More frequent saves
config.eval_steps = 50  # More frequent evaluation

# Line 124: Update LoRA dropout
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.1,  # Increased from 0.05
    bias="none",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "visual.merger.mlp.0", "visual.merger.mlp.2"
    ],
    task_type=TaskType.CAUSAL_LM,
)

# After line 237: Add learning rate scheduler
training_args = TrainingArguments(
    ...,
    lr_scheduler_type="cosine",  # ADD THIS LINE
    warmup_ratio=0.1,  # Increase from 0.05
    ...
)
```

**Also update**: `config.py` line 33
```python
num_frames: int = 6  # Change from 3
```

**And**: `config.py` line 24
```python
weight_decay: float = 0.05  # Change from 0.01
```

---

## How to Run Training After Changes

```bash
# 1. Activate environment
cd /home/ubuntu/vlm-autonomous-mobility
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility

# 2. Verify changes
echo "Checking num_frames..."
grep "num_frames:" tasks/object_tracking/config.py

echo "Checking weight_decay..."
grep "weight_decay:" tasks/object_tracking/config.py

# 3. Start training in tmux
tmux new-session -s training-improved "python tasks/object_tracking/train_improved.py 2>&1 | tee /data/training_improved.log"

# 4. Monitor progress
tail -f /data/training_improved.log

# Or attach to tmux
tmux attach-session -t training-improved
# Detach: Ctrl+B then D
```

---

## Expected Timeline & Results

### Scenario 1: Quick Experiment (~12 hours)

**Changes**: Only num_frames=6 and lr=3e-5

**Steps**:
1. Edit `config.py` line 33: `num_frames: int = 6`
2. Edit `train_fixed.py` line 182: `config.learning_rate = 3e-5`
3. Run training for 5 epochs

**Expected Results**:
- HOTA: **42-43%** (+2-3% improvement)
- DetA: **28-30%** (+6-8% improvement)
- Training time: ~12 hours
- Risk: **Low**

### Scenario 2: Full Implementation (~12 hours)

**Changes**: All 5 changes above

**Steps**:
1. Create `train_improved.py` (copy + modify `train_fixed.py`)
2. Edit `config.py`: num_frames=6, weight_decay=0.05
3. Run training for 5 epochs

**Expected Results**:
- HOTA: **43-44%** (+3-4% improvement)
- DetA: **30-32%** (+8-10% improvement)
- Training time: ~12 hours
- Risk: **Low**

---

## Evaluation After Training

```bash
# 1. Create evaluation script for new checkpoint
cd /home/ubuntu/vlm-autonomous-mobility/tasks/object_tracking

# 2. Copy and modify existing eval script
cp eval_checkpoint200_hota.py eval_improved_checkpoint.py

# 3. Edit checkpoint path (line 17):
# OLD: checkpoint_path = "/data/checkpoints/qwen25vl-rmot-multiobject/checkpoint-200"
# NEW: checkpoint_path = "/data/checkpoints/qwen25vl-rmot-v2-improved/checkpoint-XXX"
#      (Replace XXX with actual checkpoint number)

# 4. Run evaluation
python eval_improved_checkpoint.py
```

---

## Comparison Table (Before vs After)

| Metric | Current (ckpt-200) | Expected (Quick) | Expected (Full) | Target |
|--------|-------------------|------------------|-----------------|---------|
| **HOTA** | 39.94% | 42-43% | 43-44% | 45% |
| **DetA** | 22.24% | 28-30% | 30-32% | 35% |
| **AssA** | 71.72% | 72-74% | 73-75% | 75% |
| **Training Time** | ✓ Done | 12 hours | 12 hours | - |
| **Risk** | - | Low | Low | - |

---

## Important Notes

### Why num_frames=6 Specifically?

**Current Mismatch**:
- Training: 3 frames
- Demo inference: 6 frames (in `demo_sequence_0015_checkpoint300_full.py`)

**Alignment**: Using 6 frames for both training and inference ensures consistency and better performance.

### Why Not More Than 6 Frames?

**Trade-offs**:
- **Memory**: 6 frames already use significant GPU memory
- **Training speed**: More frames = slower training
- **Diminishing returns**: Beyond 6 frames, improvement is marginal

**Recommendation**: Start with 6 frames. If results are good, experiment with 9 frames later.

### Key Insight from Deterministic Evaluation

From the November 5, 2025 evaluation:
```
Checkpoint-200 (7.5% trained):  39.94% HOTA ← PEAK
Checkpoint-300 (11.2% trained): 39.36% HOTA ← Decline
Checkpoint-400 (15.0% trained): 39.65% HOTA ← Overfitting
```

**Lesson**: Performance peaks early! With better hyperparameters, we can maintain performance longer and reach higher peaks.

---

## Troubleshooting

### If Training Runs Out of Memory

**Solution 1**: Reduce batch size
```python
# In config.py or train_improved.py
config.gradient_accumulation_steps = 16  # Increase from 8
```

**Solution 2**: Use 5 frames instead of 6
```python
# In config.py
num_frames: int = 5  # Compromise between 3 and 6
```

### If Training is Too Slow

**Solution**: Reduce evaluation frequency temporarily
```python
# In train_improved.py
config.eval_steps = 100  # Back to original
config.save_steps = 100
```

### If Results Are Worse

**Fallback**: Checkpoint-200 is already very good (39.94% HOTA, beats baseline by 4.9%)
- Use checkpoint-200 as final model
- No shame in using what works!

---

## Files to Check Before Starting

1. **Current best checkpoint**:
   ```bash
   ls -lh /data/checkpoints/qwen25vl-rmot-multiobject/checkpoint-200/
   ```

2. **Config file**:
   ```bash
   cat tasks/object_tracking/config.py | grep -A 2 "num_frames\|weight_decay"
   ```

3. **Training script**:
   ```bash
   head -n 200 tasks/object_tracking/train_fixed.py | grep -A 3 "learning_rate\|lora_dropout"
   ```

---

## Success Criteria

After training, consider the implementation successful if:
- ✅ HOTA ≥ 42% (beating current 39.94%)
- ✅ DetA ≥ 28% (improving current 22.24%)
- ✅ AssA ≥ 72% (maintaining current 71.72%)
- ✅ No training crashes or OOM errors
- ✅ Checkpoints save successfully

---

## Post-Vacation Checklist

Before starting:
- [ ] Read this file
- [ ] Check SUMMARY.md for context
- [ ] Verify GPU is available: `nvidia-smi`
- [ ] Confirm conda environment: `conda env list`
- [ ] Review deterministic evaluation results: `/data/deterministic_hota_results_all_checkpoints.json`

During training:
- [ ] Monitor GPU memory: `watch -n 5 nvidia-smi`
- [ ] Check training logs: `tail -f /data/training_improved.log`
- [ ] Verify checkpoints are saved: `ls /data/checkpoints/qwen25vl-rmot-v2-improved/`

After training:
- [ ] Run deterministic evaluation on new checkpoint
- [ ] Compare with checkpoint-200 baseline
- [ ] Create demo video with new checkpoint
- [ ] Update SUMMARY.md with results

---

## Quick Start Command (Copy-Paste After Vacation)

```bash
# Navigate to project
cd /home/ubuntu/vlm-autonomous-mobility

# Activate environment
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility

# Create improved training script
cp tasks/object_tracking/train_fixed.py tasks/object_tracking/train_improved.py

# Edit config.py (change num_frames to 6, weight_decay to 0.05)
nano tasks/object_tracking/config.py
# Line 33: num_frames: int = 6
# Line 24: weight_decay: float = 0.05

# Edit train_improved.py (change learning rate, lora_dropout, eval_steps)
nano tasks/object_tracking/train_improved.py
# Line 182: config.learning_rate = 3e-5
# Line 124: lora_dropout=0.1
# Line 184-185: save_steps=50, eval_steps=50

# Start training
tmux new-session -s training-improved \
  "python tasks/object_tracking/train_improved.py 2>&1 | tee /data/training_improved.log"

# Monitor (in separate terminal)
tail -f /data/training_improved.log
```

---

## Contact Info (After Vacation)

If you need help, check these files:
1. This file: `IMPROVEMENT_PLAN.md`
2. Main summary: `SUMMARY.md`
3. Deterministic results: `/data/deterministic_hota_results_all_checkpoints.json`
4. Training logs: `/data/training_improved.log` (after starting)

**Best checkpoint location**: `/data/checkpoints/qwen25vl-rmot-multiobject/checkpoint-200/`

---

## Have a Great Vacation! 🌴

Everything is documented and ready for implementation when you return!
