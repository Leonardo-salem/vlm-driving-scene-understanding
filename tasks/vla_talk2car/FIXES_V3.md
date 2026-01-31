# VLA Talk2Car-Trajectory - V3 Fixes Documentation

**Date**: January 30, 2026
**Status**: Training started with all fixes - early metrics look VERY promising!

---

## Summary of Issues Identified

Based on analysis from Opus 4.5 web (documented in `opus.md`), we identified 5 critical issues:

| Issue | Problem | Impact |
|-------|---------|--------|
| #1 | GRU hidden state initialized to zeros | Model ignores command |
| #2 | Mean pooling over hidden states | **CRITICAL** - dilutes command signal |
| #3 | No endpoint loss | Poor FDE |
| #4 | Teacher forcing is batch-level | Poor training signal |
| #5 | No scheduled sampling | Suboptimal convergence |

---

## Fixes Implemented

### Fix #1: GRU Hidden State Initialization from Context

**File**: `model.py`, lines 118-120 and 150-154

**Before**:
```python
# In __init__: nothing

# In forward:
h = torch.zeros(
    self.num_gru_layers, batch_size, self.gru_hidden_dim,
    device=device, dtype=dtype
)
```

**After**:
```python
# In __init__:
self.h_init = nn.Linear(gru_hidden_dim, gru_hidden_dim * num_gru_layers)

# In forward:
h_flat = self.h_init(context)  # (batch, gru_hidden_dim * num_layers)
h = h_flat.view(batch_size, self.num_gru_layers, self.gru_hidden_dim)
h = h.permute(1, 0, 2).contiguous()  # (num_layers, batch, gru_hidden_dim)
```

**Why**: Primes the GRU memory with command/scene information from the very first timestep.

---

### Fix #2: Last-Token Pooling (CRITICAL)

**File**: `model.py`, lines 300-314

**Before**:
```python
# Mean pooling over all tokens
if attention_mask is not None:
    mask = attention_mask.unsqueeze(-1).float()
    pooled = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
else:
    pooled = last_hidden_state.mean(dim=1)
```

**After**:
```python
# Last-token pooling - only the LAST token has seen the entire command
if attention_mask is not None:
    seq_lengths = attention_mask.sum(dim=1) - 1  # Index of last real token
    batch_idx = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    pooled = last_hidden_state[batch_idx, seq_lengths.long()]
else:
    pooled = last_hidden_state[:, -1, :]

# Cast to float32 for trajectory head (VLM outputs bfloat16)
pooled = pooled.float()
```

**Why**: Qwen2.5-VL is a causal (decoder-only) model. Only the LAST token has seen the entire input. Mean pooling dilutes the command signal with early tokens that haven't seen "turn left" yet.

---

### Fix #3: Endpoint Loss

**File**: `model.py`, lines 333, 399-405, 414-415, 435, 460-464, 472, 481

**Added parameter**:
```python
endpoint_weight: float = 1.0,
```

**Added loss computation**:
```python
endpoint_loss = nn.functional.mse_loss(
    pred_trajectory[:, -1, :],
    gt_trajectory[:, -1, :]
)

total_loss = (
    main_loss +
    smoothness_weight * smoothness_loss +
    velocity_weight * velocity_loss +
    length_weight * length_loss +
    endpoint_weight * endpoint_loss  # NEW
)
```

**Why**: Extra emphasis on final destination improves FDE metric.

---

### Fix #4: Per-Sample Teacher Forcing

**File**: `model.py`, lines 161-169

**Before**:
```python
# Batch-level: ALL samples use GT or NONE do
if gt_trajectory is not None and teacher_forcing_ratio > 0 and self.training:
    use_teacher = torch.rand(1).item() < teacher_forcing_ratio
    if use_teacher:
        current_pos = gt_trajectory[:, t, :].to(dtype)
```

**After**:
```python
# Per-sample: each sample independently uses GT or prediction
if gt_trajectory is not None and teacher_forcing_ratio > 0 and self.training:
    use_teacher_mask = torch.rand(batch_size, device=device) < teacher_forcing_ratio
    use_teacher_mask = use_teacher_mask.unsqueeze(-1)  # (batch, 1)
    gt_pos = gt_trajectory[:, t, :].to(dtype)
    current_pos = torch.where(use_teacher_mask, gt_pos, current_pos)
```

**Why**: More diverse training signal within each batch.

---

### Fix #5: Scheduled Sampling

**File**: `train.py`, lines 60-61, 64-65, 281-286

**Added arguments**:
```python
parser.add_argument("--tf_decay", action="store_true",
                    help="Enable scheduled sampling (decay teacher forcing from 1.0 to 0.1)")
parser.add_argument("--endpoint_weight", type=float, default=1.0,
                    help="Weight for endpoint/destination loss")
```

**Added scheduled decay**:
```python
# Before each epoch
if args.tf_decay:
    # Decay from 1.0 to 0.1 over training
    current_tf_ratio = max(0.1, 1.0 - (epoch / args.epochs) * 0.9)
else:
    current_tf_ratio = args.teacher_forcing_ratio
```

**Why**: Start with high teacher forcing (learn basics), decay it (learn to handle own errors).

---

### Additional Fix: dtype Mismatch

**File**: `model.py`, line 314

**Added**:
```python
pooled = pooled.float()
```

**Why**: VLM outputs bfloat16, trajectory head expects float32.

---

## Training Configuration (V3)

```bash
python -m tasks.vla_talk2car.train \
    --data_root /extra-volume-300gb/datasets/talk2car_trajectory/data \
    --output_dir /extra-volume-300gb/models/qwen25vl-3b-vla-talk2car-gru-v3 \
    --epochs 10 \
    --batch_size 4 \
    --gradient_accumulation_steps 4 \
    --lr 2e-5 \
    --lora_r 64 \
    --lora_alpha 128 \
    --gru_hidden_dim 256 \
    --num_gru_layers 2 \
    --tf_decay \                    # NEW: scheduled sampling
    --length_loss_weight 0.5 \
    --endpoint_weight 1.0 \         # NEW: endpoint loss
    --eval_every 50 \               # Early eval for sanity check
    --save_every 50 \
    --log_every 10 \
    --num_workers 4
```

---

## Early Results (Step ~80)

| Metric | V2 (Before Fixes) | V3 (After Fixes) | Target |
|--------|-------------------|------------------|--------|
| Train ADE | ~5.28m | **2.17m** | < 5.01m |
| Train FDE | ~14.7m | **1.52m** | < 8.46m |
| Val ADE | 18.24m | TBD | < 5.01m |
| Val FDE | 40.96m | TBD | < 8.46m |

**Note**: Training metrics look very promising! Waiting for validation at step 50.

---

## Files Modified

| File | Changes |
|------|---------|
| `model.py` | Fixes #1, #2, #3, #4, dtype fix |
| `train.py` | Fix #5, endpoint_weight arg |

---

## Key Insights

1. **Last-token pooling was likely the biggest issue** - mean pooling diluted the "turn left" signal
2. **GRU hidden state init** helps the model condition on commands from the start
3. **Per-sample teacher forcing** provides better training diversity
4. **Endpoint loss** directly optimizes for FDE metric

---

## Checkpoints Location

- V3: `/extra-volume-300gb/models/qwen25vl-3b-vla-talk2car-gru-v3/`
- V2 (deleted): `/extra-volume-300gb/models/qwen25vl-3b-vla-talk2car-gru-v2/`

---

## Next Steps

1. Wait for validation metrics at step 50
2. If validation looks good, run full training
3. Create demo video to verify turn commands work
4. Compare against CNN baseline (ADE: 5.01m, FDE: 8.46m)

---

## Reference Documents

- `opus.md` - Original analysis from Opus 4.5 web
- `SESSION_HANDOFF.md` - Previous session documentation
- `/home/ubuntu/vlm-autonomous-mobility/VLA_TALK2CAR_STATUS.md` - Quick status
