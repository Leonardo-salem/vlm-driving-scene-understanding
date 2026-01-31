# VLA Trajectory Prediction - Issues and Fixes

I've been analyzing the VLA trajectory prediction task with another Claude instance (Claude Opus on claude.ai). We identified several potential issues in the current implementation that may explain why the model struggles to predict turns and produces trajectories that are too short. I need you to verify these findings (they might be correct, but they might be wrong as well) and implement fixes if they are correct.

## Context

- **Task**: Predict 20 trajectory waypoints from frontal image + top-down image + natural language command
- **Current performance**: ADE ~10m, FDE ~17m (baseline to beat: ADE 5.01m, FDE 8.46m)
- **Observed behavior**: Model predicts mostly straight, short trajectories regardless of turn commands

---

## ISSUE #1: GRU Hidden State Initialized to Zeros

**Location**: `tasks/vla_talk2car/model.py`, `AutoregressiveTrajectoryHead.forward()`, around line 169

**Current code**:
```python
h = torch.zeros(
    self.num_gru_layers, batch_size, self.gru_hidden_dim,
    device=device, dtype=dtype
)
```

**Problem**: The GRU hidden state is the recurrent memory. Initializing it to zeros means the GRU starts with no knowledge of the command or scene context. The context vector is only fed as input concatenated with position, but that's not the same as having it in the hidden state which controls the gating mechanisms.

**Proposed fix**: Initialize hidden state from the context vector.

In `__init__`, add:
```python
self.h_init = nn.Linear(gru_hidden_dim, gru_hidden_dim * num_gru_layers)
```

In `forward()`, replace the zeros initialization with:
```python
context = self.context_proj(hidden_states)
h_flat = self.h_init(context)  # (batch, gru_hidden_dim * num_layers)
h = h_flat.view(self.num_gru_layers, batch_size, self.gru_hidden_dim).contiguous()
```

**Please verify**: Is this analysis correct? Does the current zero initialization limit the GRU's ability to use command information?

---

## ISSUE #2: Mean Pooling Over Hidden States

**Location**: `tasks/vla_talk2car/model.py`, `Qwen25VL_VLA.forward()`, around lines 251-255

**Current code**:
```python
if attention_mask is not None:
    mask = attention_mask.unsqueeze(-1).float()
    pooled = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
else:
    pooled = last_hidden_state.mean(dim=1)
```

**Problem**: Qwen2.5-VL is a causal language model. Due to causal masking, each token's hidden state only contains information from preceding tokens. The last token's hidden state is the only one that has seen the entire input including the full command. Mean pooling dilutes this by averaging with earlier tokens that have incomplete information.

For commands like "turn left after the barrier", the directional intent ("turn left") is encoded most strongly in the final tokens. Mean pooling weakens this signal.

**Proposed fix**: Use last-token pooling:
```python
if attention_mask is not None:
    seq_lengths = attention_mask.sum(dim=1) - 1  # Index of last real token
    batch_idx = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    pooled = last_hidden_state[batch_idx, seq_lengths]
else:
    pooled = last_hidden_state[:, -1, :]
```

**Please verify**: Can you confirm that Qwen2.5-VL uses causal attention and that last-token pooling would be more appropriate here?

---

## ISSUE #3: Loss Function Missing Endpoint Emphasis

**Location**: `tasks/vla_talk2car/model.py`, `compute_loss()`, around lines 310-360

**Current code**:
```python
main_loss = nn.functional.mse_loss(pred_trajectory, gt_trajectory)
# ... smoothness, velocity, length losses added
```

**Problem**: All 20 waypoints contribute equally to the MSE loss. For trajectory prediction, the final destination (FDE) is often more important than intermediate points. A trajectory going the correct direction but ending 10 meters short is worse than one with small intermediate deviations.

**Proposed fix**: Add explicit endpoint loss term:
```python
# Add to compute_loss parameters:
endpoint_weight: float = 1.0,

# Add after main_loss computation:
endpoint_loss = nn.functional.mse_loss(
    pred_trajectory[:, -1, :], 
    gt_trajectory[:, -1, :]
)

# Include in total:
total_loss = (
    main_loss +
    endpoint_weight * endpoint_loss +
    smoothness_weight * smoothness_loss +
    velocity_weight * velocity_loss +
    length_weight * length_loss
)
```

Also update `compute_loss_detailed()` to include this new term.

**Please verify**: Does this make sense for the Talk2Car-Trajectory task? Should the endpoint weight be higher (e.g., 2.0)?

---

## ISSUE #4: Teacher Forcing is Batch-Level, Not Sample-Level

**Location**: `tasks/vla_talk2car/model.py`, `AutoregressiveTrajectoryHead.forward()`, around lines 180-184

**Current code**:
```python
if gt_trajectory is not None and teacher_forcing_ratio > 0 and self.training:
    use_teacher = torch.rand(1).item() < teacher_forcing_ratio
    if use_teacher:
        current_pos = gt_trajectory[:, t, :].to(dtype)
```

**Problem**: `torch.rand(1).item()` generates a single random number. At each timestep, either ALL samples in the batch use teacher forcing, or NONE do. This is coarse-grained and doesn't provide diverse training signal within a batch.

**Proposed fix**: Per-sample teacher forcing:
```python
if gt_trajectory is not None and teacher_forcing_ratio > 0 and self.training:
    use_teacher_mask = torch.rand(batch_size, device=device) < teacher_forcing_ratio
    use_teacher_mask = use_teacher_mask.unsqueeze(-1)  # (batch, 1)
    gt_pos = gt_trajectory[:, t, :].to(dtype)
    current_pos = torch.where(use_teacher_mask, gt_pos, current_pos)
```

**Please verify**: Is this a correct understanding of the current behavior? Would per-sample masking help?

---

## ISSUE #5 (Lower Priority): No Scheduled Sampling

**Location**: `tasks/vla_talk2car/train.py`

**Current behavior**: `teacher_forcing_ratio` is constant throughout training (default 0.5).

**Problem**: At the start of training, the model benefits from heavy teacher forcing. As training progresses, it should learn to rely on its own predictions. Constant ratio may not be optimal.

**Proposed fix**: In `train.py`, before the forward pass in the training loop:
```python
# Decay teacher forcing from 1.0 to 0.1 over epochs
current_tf_ratio = max(0.1, 1.0 - (epoch / args.epochs) * 0.9)

# Pass to model
outputs = model(
    ...
    teacher_forcing_ratio=current_tf_ratio,
)
```

---

## Questions for You (Claude Code)

1. **Can you verify the Qwen2.5-VL-3B hidden size?** The code assumes 2048 (`self.hidden_dim = self.vlm.config.hidden_size`). Is this correct?

2. **Is the `image_grid_thw` handling in `collate_fn` correct?** It concatenates across batch:
   ```python
   result["image_grid_thw"] = torch.cat([item["image_grid_thw"] for item in batch], dim=0)
   ```
   Does Qwen2.5-VL expect this format for batched inputs?

3. **The prompt asks the model to "output trajectory as a list of 20 waypoints" but we never decode text—we only use hidden states.** Could this prompt mismatch confuse the model? Should we change the prompt to something like "Understand this driving command and prepare to execute it"?

4. **Are there any other issues you can identify** in the model, dataset, or training code that could explain the poor trajectory predictions?

---

## Requested Actions

1. **Verify** each issue above and tell me if my analysis is correct or if I'm missing something.

2. **Implement** fixes #1, #2, #3, and #4 in `model.py`.

3. **Implement** scheduled sampling (fix #5) in `train.py`.

4. **Add the `endpoint_weight` parameter** to training args in `train.py`.

5. **Run a quick test** to make sure the model still initializes and forward passes correctly after changes.

Please proceed with verification first, then implementation. Let me know if you disagree with any of the proposed fixes or have better alternatives.
