# Text-Based Trajectory VLA for Talk2Car

## Overview

This is a **simplified** approach to trajectory prediction using Vision-Language-Action models.
Instead of adding separate trajectory heads (MLP, GRU, diffusion), we let the VLM **directly generate
trajectory coordinates as text**.

## Architecture

```
Input:  [Frontal Image] + [Top-Down Image] + "Command: {text}. Predict trajectory:"
Output: "0.52,0.85;0.53,0.82;0.55,0.78;...;0.71,0.42"
         └─────────────────────────────────────────┘
                    20 waypoints as text
```

**No separate action head!** Just fine-tune the VLM with LoRA.

## Why This Works Better

| Issue | Your GRU Approach | This Text Approach |
|-------|-------------------|-------------------|
| Train-test mismatch | Teacher forcing creates gap | No teacher forcing needed |
| Accumulated errors | Delta prediction compounds | Independent token prediction |
| Coordinate system | Learned start position | Ego-centric, fixed origin |
| Complexity | GRU + delta + TF scheduling | Just cross-entropy loss |

## Key Design Decisions

### 1. Ego-Centric Coordinates
All trajectories are relative to the ego vehicle position (0, 0).
This removes the need to learn "where is the ego" from each image.

### 2. Normalized Range
Coordinates normalized to [-1, 1] representing ~100m range.
This keeps the numbers small and consistent.

### 3. Text Format
```
"x1,y1;x2,y2;x3,y3;...;x20,y20"
```
- 2 decimal places (enough precision, fewer tokens)
- Semicolon separator between waypoints
- Comma separator between x,y

### 4. Simple Loss
Just standard language modeling cross-entropy loss.
No special trajectory loss, smoothness loss, endpoint loss, etc.

## Files

- `dataset.py` - Dataset that formats trajectories as text
- `model.py` - VLM + LoRA (no action head)
- `train.py` - Training script
- `demo.py` - Visualization script

## Usage

### Training
```bash
python train.py \
    --data_root /path/to/talk2car_trajectory/data \
    --output_dir ./outputs/text-trajectory \
    --epochs 10 \
    --batch_size 2 \
    --lr 2e-5
```

### Demo
```bash
python demo.py \
    --checkpoint ./outputs/text-trajectory/best_model \
    --num_samples 20
```

## Expected Results

Based on OpenDriveVLA and similar approaches:

| Metric | CNN Baseline | Expected VLM |
|--------|--------------|--------------|
| ADE    | 5.01m        | ~3-4m        |
| FDE    | 8.46m        | ~5-7m        |

## How It Compares to Your Original Approach

Your original GRU-based approach:
```
VLM → Last Token Hidden → GRU → Delta Prediction → Accumulated Trajectory
                         ↑
                    Teacher Forcing
```

This text-based approach:
```
VLM → Generate Text → Parse → Trajectory
```

**Much simpler, fewer failure modes.**

## Next Steps After This Works

1. **MLP Head** - If you want faster inference, add a simple MLP head
2. **Diffusion** - For multimodal trajectory distributions
3. **Multi-task** - Add object referral as auxiliary task

But start simple first!
