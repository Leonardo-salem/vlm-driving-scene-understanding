# RMOT Training Configuration Fixes - October 20, 2025

## Problem Identified

**Training with 5e-4 learning rate failed:**
- Loss plateaued around 1.2-1.4
- Accuracy stuck at 0% for 75+ consecutive steps (steps 75-150)
- Gradient explosion at step 150 (grad_norm: 1543)
- Training ran for 1h 21min with no progress

## Root Cause Analysis

### Evidence from Successful object_referral Implementation:
- **Phase 1 (Failed):** LR=1e-3 → 58% AP50, unstable
- **Phase 2 (Success):** LR=5e-5 → **77% AP50** ✅
- Used Talk2Car dataset (single object detection)
- Qwen2.5-VL-7B with QLoRA (r=64, alpha=128)

### Research Findings:
1. **Qwen2.5-VL fine-tuning best practices:** 5e-6 to 5e-5 LR range
2. **Multi-object tasks:** Need LOWER LR than single-object, not higher
3. **VLM-R1 reinforcement learning:** Uses 1e-6 (very conservative)
4. **RMOT was using 5e-4:** 10x too high!

## Configuration Changes Applied

| Parameter | Old Value (Failed) | New Value (Fixed) | Reason |
|-----------|-------------------|-------------------|---------|
| **learning_rate** | **5e-4** | **5e-5** | Match proven object_referral success (10x reduction) |
| **warmup_ratio** | 0.03 | **0.1** | Better stability at start (3.3x increase) |
| **weight_decay** | 0.01 | **0.05** | Prevent overfitting during longer training (5x increase) |
| **num_train_epochs** | 3 | **8** | Multi-object needs more training |
| **lora_r** | 32 | **64** | Match object_referral optimized config (2x capacity) |
| **lora_alpha** | 64 | **128** | Scale with lora_r (2x increase) |
| **lora_dropout** | 0.05 | **0.1** | Better regularization (2x increase) |
| **eval_steps** | 25 | **100** | Reduce eval overhead, more stable |
| **save_steps** | 50 | **100** | Reduce checkpoint overhead |
| **early_stopping_patience** | 5 | **10** | Give model more time before stopping |
| **max_grad_norm** | (none) | **0.5** | NEW: Gradient clipping to prevent explosion |
| **label_smoothing_factor** | (none) | **0.1** | NEW: Prevent overconfidence |
| **output_dir** | qwen25vl-3b-rmot | **qwen25vl-3b-rmot-corrected** | Separate from failed run |

## Key Insights

### Why Multi-Object is Harder:
- **Talk2Car (single-object):** 1 bbox per expression
- **Refer-KITTI-V2 (multi-object):** Variable number of bboxes (1-N objects)
- Multi-object requires:
  - Lower LR (not higher!)
  - More training epochs
  - Larger LoRA capacity
  - Better regularization

### What Was Already Correct:
✅ Cosine LR scheduler (in train.py)
✅ Batch size 2 + gradient accumulation 4 (effective batch = 8)
✅ BFloat16 precision
✅ Gradient checkpointing
✅ Output format (JSON array approach for multi-object)
✅ Training approach (multi-object from start, not staged single→multi)

### What Was Wrong:
❌ Learning rate 10x too high
❌ Insufficient warmup
❌ Too short training (3 epochs vs 8)
❌ Small LoRA capacity for harder task
❌ No gradient clipping
❌ No label smoothing

## Expected Results with Corrected Config

### Timeline:
- **Total steps:** 7,438 samples × 8 epochs ÷ 8 effective_batch = ~7,438 steps
- **Time per step:** ~3 seconds
- **Total time:** ~6.2 hours (vs 17 hours for 3 epochs with more eval overhead)

### Expected Progress Checkpoints:
- **Step 100 (~8 min):** Loss should decrease steadily, no gradient explosion
- **Step 300 (~25 min):** Should see first non-zero accuracy (1-5%)
- **Step 1000 (~1.4 hours):** Accuracy 10-20%
- **Step 3000 (~2.5 hours):** Accuracy 30-50%
- **Step 7000 (~5.8 hours):** Accuracy 50-70% (target)

### What to Monitor:
1. **Loss:** Should decrease steadily (not plateau)
2. **Gradient norms:** Should stay under 10 (clipping at 0.5)
3. **Accuracy:** Should show improvement by step 300
4. **eval_mean_iou:** Should increase gradually

### Success Criteria:
- ✅ No gradient explosions (norm stays < 10)
- ✅ Loss decreases steadily below 1.0
- ✅ Accuracy > 0% by step 300
- ✅ Final accuracy 50-70% (multi-object is harder than single-object's 77%)

## Comparison to SOTA

**SOTA on Refer-KITTI-V2:**
- TempRMOT: 37% HOTA
- JustHook: 44% HOTA

**Our approach (novel):**
- VLM-based (Qwen2.5-VL) instead of DETR-based
- If successful, this is publishable research!
- Target: 50-70% detection accuracy (reasonable baseline)

## Files Modified

1. **tasks/rmot/config.py** - Updated all hyperparameters
2. **tasks/rmot/train.py** - Added max_grad_norm and label_smoothing_factor
3. **Backups created:**
   - `config.py.backup_5e4lr` - Original failing config
   - `training_l40_FAILED_5e4lr.log` - Failed training log

## References

- Successful object_referral: `tasks/object_referral/train_optimized_realistic.py`
- Research agent findings: Qwen2.5-VL fine-tuning best practices
- Multi-object REC research: gRefCOCO dataset methodology

---

**Status:** Ready to start training with corrected configuration
**Date:** October 20, 2025
**Next:** Run `python -m tasks.rmot.train`
