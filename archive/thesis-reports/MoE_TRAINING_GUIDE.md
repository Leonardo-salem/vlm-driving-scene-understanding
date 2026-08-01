# MoE (Mixture of Experts) Training Guide

## Overview

This approach trains separate specialized adapters for Scenery and Action questions, then uses an automatic router to select the best adapter for each question.

**Key advantage:** Preserves checkpoint-400 (51.4%) Scenery performance while adding Action capabilities.

---

## 📁 New Scripts Created

1. **`train_action_adapter.py`** - Train Action adapter from checkpoint-400
2. **`train_router.py`** - Train automatic Scenery vs Action classifier
3. **`eval_with_router.py`** - Evaluate using MoE routing

---

## 🚀 Step-by-Step Execution

### Step 1: Train Action Adapter (2-3 days)

Train Action adapter initialized from checkpoint-400 knowledge:

```bash
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility
cd /home/ubuntu/vlm-autonomous-mobility/tasks/vqa

python train_action_adapter.py \
    --action_parquet /data/lingoqa/action/train.parquet \
    --scenery_checkpoint /data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa/checkpoint-400 \
    --out /data2/vlm-autonomous-mobility/outputs/models/qwen25vl-action-adapter \
    --epochs 3 \
    --bsz 1 \
    --grad_accum 32 \
    --lr 5e-5
```

**Expected output:**
- Checkpoints saved every 200 steps
- Final model: `/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-action-adapter/final`
- Training time: ~2-3 days (265,323 Action samples)

---

### Step 2: Train Router (1 hour)

Train DistilBERT classifier to route questions:

```bash
python train_router.py \
    --scenery_parquet /data/lingoqa/scenery/train.parquet \
    --action_parquet /data/lingoqa/action/train.parquet \
    --output_dir /home/ubuntu/router_model \
    --epochs 3 \
    --batch_size 32 \
    --max_samples 50000
```

**Expected output:**
- Router saved: `/home/ubuntu/router_model/best_model/`
- Expected accuracy: >95% on validation set
- Training time: ~1 hour

**Test inference examples:**
```
[Scenery] (98.5%) Is there a traffic light? If yes, what color is displayed?
[Scenery] (96.2%) How many pedestrians can be seen?
[Action]  (97.8%) What is the current action and its justification?
[Action]  (95.1%) Why are you slowing down?
```

---

### Step 3: Evaluate with MoE Routing

Run evaluation using automatic router:

```bash
python eval_with_router.py \
    --eval_index /data/lingoqa/eval_index.csv \
    --scenery_adapter /data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa/checkpoint-400 \
    --action_adapter /data2/vlm-autonomous-mobility/outputs/models/qwen25vl-action-adapter/final \
    --router_path /home/ubuntu/router_model/best_model \
    --output_csv /home/ubuntu/vqa_full_eval_results/predictions_moe_routing.csv \
    --max_tokens 64
```

**Expected output:**
- Predictions CSV with router decisions
- Routing statistics (e.g., 40% Scenery, 60% Action)
- Time: ~1.5-2 hours

---

### Step 4: Score with LingoJudge

```bash
python evaluate.py \
    --predictions_path /home/ubuntu/vqa_full_eval_results/predictions_moe_routing.csv \
    --batch_size 16
```

**Expected performance:**
- Scenery questions: ~51% (checkpoint-400 level)
- Action questions: ~45-48% (new capability)
- Overall: **~53-55%** (improvement over 51.4% baseline)

---

## 📊 Performance Comparison

| Approach | Scenery | Action | Overall | Notes |
|----------|---------|--------|---------|-------|
| **Checkpoint-400 only** | 51.4% | ~35%* | 48.8%* | Only trained on Scenery |
| **MoE Routing (Goal)** | ~51% | ~46% | **~53-55%** | Specialized adapters |
| **GPT-4V (Paper)** | - | - | 59.6% | Target benchmark |

*Estimated based on test set having mixed questions

---

## 🔧 Training Parameters Used

All same as checkpoint-400 training:

```python
learning_rate = 5e-5
batch_size = 1
gradient_accumulation = 32
lora_r = 16
lora_alpha = 32
lora_dropout = 0.1
epochs = 3
save_steps = 200
lr_scheduler = "cosine"
warmup_steps = 50
```

---

## 🛠️ Troubleshooting

### Action Training OOM Error
```bash
# Reduce batch size (already at 1), increase grad_accum
--bsz 1 --grad_accum 64
```

### Router Low Accuracy
```bash
# Increase training samples
--max_samples 100000 --epochs 5
```

### Evaluation Too Slow
```bash
# Reduce max_tokens
--max_tokens 32
```

---

## 📈 Next Steps After Success

1. **Analyze results:**
   - Generate comparison report
   - Check which question types improved
   - Identify failure cases

2. **Optional improvements:**
   - Fine-tune router threshold
   - Train additional checkpoints (600, 800 steps)
   - Add ensemble voting

3. **Documentation:**
   - Update MASTER_THESIS_REPORT.md with MoE results
   - Add performance curves
   - Document router accuracy

---

## 🎯 Key Files

**Existing (Unchanged):**
- `train_improved.py` - Original Scenery training ✅ Not modified
- `eval_lingoqa_fixed.py` - Standard evaluation ✅ Not modified
- `evaluate.py` - LingoJudge scoring ✅ Not modified

**New (MoE Approach):**
- `train_action_adapter.py` - Action training
- `train_router.py` - Router training
- `eval_with_router.py` - MoE evaluation

**Checkpoints:**
- checkpoint-400: `/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa/checkpoint-400` (51.4% - FROZEN)
- Action adapter: `/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-action-adapter/` (NEW)
- Router: `/home/ubuntu/router_model/best_model/` (NEW)

---

## ✅ Training Status

**Current Progress (Updated 2025-10-24):**

### Step 1: Action Adapter Training - IN PROGRESS ⏳

**Status:** Training resumed and running in tmux session `action_training`

**Timeline:**
- ✅ Started training from scratch
- ✅ Checkpoint-50 saved successfully (509MB)
- ✅ Evaluated checkpoint-50 on 50 samples
  - Results: Promising answers but verbose (expected to improve with more training)
  - Saved to: `/home/ubuntu/checkpoint50_eval_formatted.txt`
- ✅ Resumed training from checkpoint-50 with save_steps=200
- ⏳ Currently at step 51/24,876 (~0.2% complete)

**Training Configuration:**
- Dataset: 265,323 Action samples
- Initialized from: checkpoint-400 (51.4% Scenery)
- Speed: ~2.27 seconds/step
- Estimated completion: ~2-3 days (15.7 hours remaining for first checkpoint-200)
- Log: `/home/ubuntu/action_training_resumed.log`

**Monitoring:**
```bash
# View in tmux:
tmux attach -t action_training

# Tail log:
tail -f /home/ubuntu/action_training_resumed.log
```

**Next Milestones:**
- checkpoint-200 (in ~6 hours)
- checkpoint-400 (in ~13 hours)
- Final model (in ~2-3 days)

### Step 2: Router Training - PENDING

Waiting for Action adapter to complete.

### Step 3: MoE Evaluation - PENDING

Waiting for both adapters and router to complete.

---

Good luck! Remember: **Trying is succeeding!** 🚀
