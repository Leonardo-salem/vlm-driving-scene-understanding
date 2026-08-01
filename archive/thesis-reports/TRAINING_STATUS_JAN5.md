# Training Status - January 5, 2026

## Current Training Job

| Field | Value |
|-------|-------|
| **Model** | Qwen2.5-VL-3B-Instruct |
| **Task** | Talk2Car Object Referral |
| **Script** | `python -m tasks.object_referral.train_3b` |
| **Working Dir** | `/home/ubuntu/vlm-autonomous-mobility` |
| **Output Dir** | `/data3/models/qwen25vl-3b-talk2car` |
| **Started** | Jan 5, 2026 ~20:23 |
| **Runtime** | ~3.5 hours (as of last check) |
| **Process ID** | 21822 |

## Training Progress

| Checkpoint | Time Saved | Epoch | Eval Loss | Mean IoU | IoU@50 |
|------------|------------|-------|-----------|----------|--------|
| checkpoint-200 | 21:31 | 0.192 | - | - | - |
| checkpoint-400 | 22:38 | 0.383 | 0.0611 | 0.1071 | 0.0851 |
| checkpoint-600 | 23:45 | 0.575 | 0.0851 | 0.0110 | 0.0009 |

**Note**: Metrics degraded from checkpoint-400 to checkpoint-600. Checkpoint-400 may be the best so far.

## Training Configuration

- **Epochs**: 1
- **Batch size**: 4
- **Gradient accumulation**: 2
- **Learning rate**: 1e-3 (constant scheduler)
- **Optimizer**: AdamW (fused)
- **Precision**: BF16
- **LoRA**: r=32, alpha=64
- **Eval/Save steps**: 200
- **Early stopping patience**: 5

## Dataset

- **Train samples**: ~8,349 (Talk2Car train split)
- **Val samples**: 1,163 (Talk2Car val split)
- **Data path**: `/data2/talk2car`

## Key Files

```
/home/ubuntu/vlm-autonomous-mobility/
├── tasks/object_referral/
│   ├── train_3b.py          # Training script
│   ├── train.py             # Trainer class
│   ├── config.py            # Configuration
│   ├── dataset.py           # Dataset loading
│   └── model.py             # Model setup
├── config/
│   └── data_paths.yaml      # Data paths config

/data3/models/qwen25vl-3b-talk2car/
├── checkpoint-200/
├── checkpoint-400/
├── checkpoint-600/
└── predictions_eval.json    # Latest eval predictions
```

## To Resume Tomorrow

### 1. Check if training completed or is still running:
```bash
ps aux | grep train_3b | grep -v grep
```

### 2. Check latest checkpoints:
```bash
ls -lat /data3/models/qwen25vl-3b-talk2car/
```

### 3. Check metrics for any checkpoint:
```bash
cat /data3/models/qwen25vl-3b-talk2car/checkpoint-XXX/trainer_state.json | python3 -c "
import json,sys
d=json.load(sys.stdin)
evals=[x for x in d.get('log_history',[]) if 'eval_loss' in x]
if evals:
    m=evals[-1]
    print(f'Epoch: {m.get(\"epoch\",0):.3f}')
    print(f'Eval Loss: {m.get(\"eval_loss\",0):.5f}')
    print(f'Mean IoU: {m.get(\"eval_mean_iou\",0):.5f}')
    print(f'IoU@50: {m.get(\"eval_iou_50\",0):.5f}')
"
```

### 4. If training stopped/crashed, restart:
```bash
cd ~/vlm-autonomous-mobility
source ~/miniconda3-persistent/etc/profile.d/conda.sh
conda activate vlm-mobility
python -m tasks.object_referral.train_3b
```

### 5. Check GPU status:
```bash
nvidia-smi
```

## Expected Total Steps

- Total samples: ~8,349
- Batch size (effective): 4 * 2 = 8
- Steps per epoch: ~1,044
- Total epochs: 1
- **Expected total steps**: ~1,044

Training should complete around checkpoint-1000 or so (with early stopping possibly triggering earlier).

## Notes

- Training uses early stopping with patience=5 based on `eval_iou_50`
- Metrics dropped significantly at checkpoint-600; may recover or early stopping may trigger
- Model saves best checkpoint based on highest IoU@50
- Wandb is disabled (mode="disabled")

## Comparison Context (Master Thesis)

This 3B model training is for comparison with the 7B model in the master thesis on VLM autonomous mobility.
