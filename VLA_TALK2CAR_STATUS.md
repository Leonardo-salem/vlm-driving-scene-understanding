# VLA Talk2Car-Trajectory - Current Status

**IMPORTANT: Read this file first when starting a new session!**

**Last Updated**: January 31, 2026 (~00:50 UTC)
**Detailed Documentation**: `tasks/vla_talk2car/FIXES_V3.md`

---

## CURRENT STATE: V3 TRAINING COMPLETED STEP 50 VALIDATION

### Validation Results (Step 50)

| Metric | V2 (Before) | V3 (After) | CNN Baseline | Status |
|--------|-------------|------------|--------------|--------|
| **Val ADE** | 18.24m | **13.60m** | 5.01m | Improved 25%, still 2.7x worse |
| **Val FDE** | 40.96m | **16.91m** | 8.46m | Improved 59%, still 2x worse |

### What This Means

**Good news:**
- V3 fixes improved validation significantly (especially FDE by 59%)
- Last-token pooling was the right direction
- Training metrics are excellent (ADE: 2.07m, FDE: 1.38m)

**Challenge:**
- Still far from CNN baseline (5.01m ADE)
- There may be deeper architectural issues

---

## CRITICAL BUGS IDENTIFIED FROM DEMO VIDEO ANALYSIS

After creating a demo video with 20 validation samples, we identified these **critical issues**:

### Bug #1: Predicted Trajectories Don't Start at Same Point as GT
- Ground truth trajectories all start from ego vehicle position (should be ~[0.1, 0.5] normalized)
- **Predicted trajectories start at DIFFERENT positions**
- This suggests the start point prediction or coordinate handling is broken

### Bug #2: Predictions Are Always Curved
- Regardless of the command (go straight, turn left, turn right, stop)
- Model outputs a similar **curved trajectory pattern**
- Suggests the GRU is collapsing to a mean trajectory and ignoring the command

### Bug #3: Direction Confusion
- Command "pass on the RIGHT" → Model predicts LEFT
- Command "park on other side" → Model goes straight
- Model doesn't understand left/right spatial language

### Bug #4: Doesn't Understand Stationary Commands
- "Wait here", "Stay stopped" → Model predicts forward movement
- Can't output a stationary/minimal trajectory

### Bug #5: Can't Do Complex Maneuvers
- "Park in reverse" → Model goes forward
- Roundabout navigation fails completely

### Demo Video Metrics (20 samples)
| Metric | Value |
|--------|-------|
| Average ADE | 18.63m |
| Average FDE | 18.91m |
| Best sample (321) | ADE=5.62m (simple "stop next to car") |
| Worst sample (139) | ADE=89.74m (direction change required) |

**Root Cause Hypothesis**: The model has learned a "forward curve" prior and doesn't properly ground language into trajectory space.

---

## Fixes Applied in V3

| Fix | Issue | Status |
|-----|-------|--------|
| #1 | GRU hidden = zeros → init from context | Applied |
| #2 | Mean pooling → **Last-token pooling** | Applied (CRITICAL) |
| #3 | No endpoint loss → Added | Applied |
| #4 | Batch-level TF → Per-sample TF | Applied |
| #5 | No scheduled sampling → `--tf_decay` | Applied |

---

## Training Still Running

Training is continuing in background. Check status:

```bash
# Check if running
ps aux | grep "tasks.vla_talk2car.train" | grep -v grep

# Check progress
tail -20 /tmp/v3_training.log

# Check validation results
cat /extra-volume-300gb/models/qwen25vl-3b-vla-talk2car-gru-v3/train.log
```

---

## Potential Next Steps (To Explore)

1. **Train longer** - Only at step 50 of 1548, metrics may still improve
2. **Increase model capacity** - Larger GRU, more layers
3. **Use only top-down image** - Trajectory is in those coordinates
4. **Add attention** - Let GRU attend to VLM features per timestep
5. **Check data processing** - Ensure coordinates are normalized correctly
6. **Try higher learning rate** - 2e-5 might be too conservative

---

## Key Paths

| What | Path |
|------|------|
| Model code | `tasks/vla_talk2car/model.py` |
| Training script | `tasks/vla_talk2car/train.py` |
| V3 Fixes docs | `tasks/vla_talk2car/FIXES_V3.md` |
| V3 Checkpoints | `/extra-volume-300gb/models/qwen25vl-3b-vla-talk2car-gru-v3/` |
| Training log | `/tmp/v3_training.log` |
| Results log | `/extra-volume-300gb/models/qwen25vl-3b-vla-talk2car-gru-v3/train.log` |

---

## Conda Environment
```bash
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility
```

---

*Status updated: January 31, 2026 ~00:50 UTC*
*Current training: V3 running in background (step 50+ complete)*
*Next action: Wait for more validation results OR investigate deeper issues*
