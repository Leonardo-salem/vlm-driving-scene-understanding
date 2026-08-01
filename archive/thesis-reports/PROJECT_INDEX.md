# 🧠 VLM Autonomous Mobility Project - Your Second Brain
**Last Updated:** October 26, 2025, 17:55 UTC
**Status:** Action Adapter Evaluation in Progress (Checkpoints 800, 1000, 1200)

---

## 📋 Quick Navigation

| Document | Purpose | Status |
|----------|---------|--------|
| **[PROJECT_INDEX.md](file:///home/ubuntu/PROJECT_INDEX.md)** (this file) | Master navigation & project overview | ✅ Current |
| **[MASTER_THESIS_REPORT.md](file:///home/ubuntu/MASTER_THESIS_REPORT.md)** | Complete thesis documentation | ✅ Updated Oct 24 |
| **[MoE_TRAINING_GUIDE.md](file:///home/ubuntu/MoE_TRAINING_GUIDE.md)** | MoE training step-by-step guide | ✅ Updated Oct 24 |
| **[CODE_CHANGES_DOCUMENTATION.md](file:///home/ubuntu/CODE_CHANGES_DOCUMENTATION.md)** | All code changes & fixes | ✅ Updated Oct 24 |
| **[MULTI_TASK_LORA_FRAMEWORK_ANALYSIS.md](file:///home/ubuntu/MULTI_TASK_LORA_FRAMEWORK_ANALYSIS.md)** | Multi-task strategy research | ✅ Complete |
| **[CONTINUAL_LEARNING_STRATEGY_ACTION_SCENERY.md](file:///home/ubuntu/CONTINUAL_LEARNING_STRATEGY_ACTION_SCENERY.md)** | Preventing catastrophic forgetting | ✅ Complete |

---

## 🎯 Project Status at a Glance

### Task 1: Object Referral (Talk2Car) - ✅ **COMPLETE**
- **Final Score:** 78.26% AP@50 on test set (2,447 samples)
- **Mean IoU:** 64.95%
- **Best Checkpoint:** checkpoint-1600
- **Training Time:** ~24 hours
- **Visualization:** 100-second video with 50 samples

### Task 2: VQA (LingoQA) - 🔄 **IN PROGRESS - MoE Approach**

**Scenery Adapter - ✅ COMPLETE**
- Checkpoint-200: **48.8%** LingoJudge score
- Checkpoint-400: **51.4%** LingoJudge score (BEST - training stopped)
- Checkpoint-600/800/1000: Evaluated, showed overfitting
- **Dataset:** LingoQA Scenery subset (148,506 samples)

**Action Adapter - 🔄 EVALUATION IN PROGRESS**
- **Training:** ✅ COMPLETE (Oct 24-26, 2025)
- **Stopped at:** Checkpoint-1200 (Oct 26, 15:46 UTC)
- **Dataset:** LingoQA Action subset (265,323 samples)
- **Initialized from:** Scenery checkpoint-400 weights (51.4% score)
- **Checkpoint-400:** **46.0%** LingoJudge score
- **Checkpoint-600:** **49.2%** LingoJudge score (+3.2% improvement)
- **Checkpoint-800:** 🔄 Currently evaluating (1/3)
- **Checkpoint-1000:** ⏳ Pending evaluation (2/3)
- **Checkpoint-1200:** ⏳ Pending evaluation (3/3)
- **Evaluation Method:** Sequential (fixed CUDA OOM from parallel attempt)
- **Tmux Session:** `action_eval` (use `tmux attach -t action_eval` to monitor)
- **Expected Completion:** ~7 hours (overnight run)

**MoE Architecture:** 2 specialized LoRA adapters + DistilBERT router
**Target:** ~53-55% overall (preserve 51.4% Scenery + add Action capability)

---

## 📊 Training Timeline

**Scenery Adapter (COMPLETE):**
```
Checkpoint-200: ✅ 48.8% LingoJudge
Checkpoint-400: ✅ 51.4% LingoJudge (BEST)
Checkpoint-600-1000: ✅ Evaluated (showed overfitting)
Decision: Use checkpoint-400 as initialization
```

**Action Adapter (TRAINING COMPLETE - EVALUATING):**
```
Training Period: Oct 24-26, 2025
Checkpoint-400: ✅ 46.0% LingoJudge
Checkpoint-600: ✅ 49.2% LingoJudge (+3.2% improvement)
Checkpoint-800: 🔄 Evaluating (step 1/3)
Checkpoint-1000: ⏳ Queued (step 2/3)
Checkpoint-1200: ⏳ Queued (step 3/3) - Training stopped here
Training stopped: Oct 26, 15:46 UTC
Evaluation method: Sequential (fixed CUDA OOM)
Tmux session: action_eval
Expected completion: ~7 hours (overnight)
```

---

## 📁 Project Directory Structure

```
/home/ubuntu/
├── PROJECT_INDEX.md                    ← YOU ARE HERE (master navigation)
├── MASTER_THESIS_REPORT.md            ← Complete thesis documentation
├── CODE_CHANGES_DOCUMENTATION.md      ← All code modifications
├── MULTI_TASK_LORA_FRAMEWORK_ANALYSIS.md     ← Multi-task research
├── CONTINUAL_LEARNING_STRATEGY_ACTION_SCENERY.md  ← Training strategies
│
├── vlm-autonomous-mobility/           ← Main codebase
│   ├── config/data_paths.yaml         ← Dataset path configurations
│   ├── tasks/
│   │   ├── object_referral/
│   │   │   ├── train.py               ← Talk2Car training (COMPLETE)
│   │   │   ├── dataset.py             ← Dataset loader
│   │   │   └── evaluate.py            ← Evaluation script
│   │   └── vqa/
│   │       ├── train_improved.py      ← LingoQA training script
│   │       ├── eval_lingoqa_fixed.py  ← Evaluation script
│   │       └── evaluate.py            ← LingoJudge scoring
│
├── vqa_full_eval_results/             ← VQA evaluation outputs
│   ├── predictions_ckpt200_full.csv
│   ├── checkpoint200_comparison_report.txt
│   ├── checkpoint200_gt_vs_generated.json
│   ├── predictions_ckpt400_full.csv
│   ├── checkpoint400_comparison_report.txt
│   └── checkpoint400_gt_vs_generated.json
│
└── eval_remaining_checkpoints.sh      ← Current running evaluation

/data/
└── lingoqa/
    ├── eval_index.csv                 ← Test set (1,000 samples)
    ├── train.csv                      ← Training set (scenery)
    └── evaluation/images/             ← Test images

/data2/
├── talk2car/                          ← Talk2Car dataset
│   ├── images/                        ← 9,217 driving scenes
│   └── commands/                      ← JSON annotations
└── vlm-autonomous-mobility/outputs/
    └── models/
        ├── qwen25vl-talk2car/         ← Talk2Car checkpoints
        │   └── checkpoint-1600/       ← BEST (78.26% AP@50)
        └── qwen25vl-lingoqa/          ← LingoQA checkpoints
            ├── checkpoint-200/        ← 48.8% LingoJudge
            ├── checkpoint-400/        ← 51.4% LingoJudge (BEST SO FAR)
            ├── checkpoint-600/
            ├── checkpoint-800/
            └── checkpoint-1000/
```

---

## 🔬 Research Documents Summary

### 1. Multi-Task LoRA Framework Analysis
**File:** `/home/ubuntu/MULTI_TASK_LORA_FRAMEWORK_ANALYSIS.md`

**Key Question:** Can we build a unified VLM for multiple tasks (VQA, detection, segmentation, captioning, tracking)?

**Answer:** ✅ **YES - proven feasible by 2024 research**

**Top Strategies:**
1. **Separate LoRA Adapters** - Zero task interference, peak performance
2. **Experience Replay** - Unified adapter with 2-8% performance trade-off
3. **MeteoRA MoE** - Automatic task routing (most advanced)

**Recommended Architecture:**
```
Qwen2.5-VL Base Model
├── vqa_scenery.safetensors (51.4%)
├── vqa_action.safetensors (~48%)
├── detection.safetensors (~65% mAP)
├── segmentation.safetensors (~60% mIoU)
└── Task Router (MoE or rule-based)
```

**Key Papers:**
- Multi LoRA Meets Vision (Nov 2024)
- MTLoRA (CVPR 2024)
- MeteoRA (May 2024)
- Unified-IO 2 (CVPR 2024)

---

### 2. Continual Learning Strategy (Action+Scenery)
**File:** `/home/ubuntu/CONTINUAL_LEARNING_STRATEGY_ACTION_SCENERY.md`

**Key Problem:** How to train on Action+Scenery without forgetting Scenery performance?

**Critical Finding:** ⚠️ **LoRA alone does NOT prevent catastrophic forgetting!**

**Proven Solutions:**

#### Strategy 1: Experience Replay + LoRA (BEST)
```python
# Train with 50% Scenery + 50% Action in every batch
replay_ratio = 0.5
learning_rate = 5e-6  # 10x lower
```
- **Scenery:** 50-52% (maintained)
- **Action:** 45-50%
- **Forgetting:** Very low

#### Strategy 2: Separate Adapters (SAFEST)
```python
# Keep Scenery frozen, train Action independently
scenery_adapter = "checkpoint-400"  # Frozen at 51.4%
action_adapter = train_new()  # New training
```
- **Scenery:** 51.4% (ZERO degradation)
- **Action:** 45-48%
- **Forgetting:** ZERO

#### Strategy 3: Low LR + Replay (CONSERVATIVE)
```python
learning_rate = 5e-6  # Very low
replay_ratio = 0.5
```
- **Scenery:** 50-51% (<1% drop)
- **Action:** 43-46%

**Recommended:** Hybrid approach - train both separate AND unified adapters for comparison

---

## 📈 Performance Tracking

### VQA (LingoQA Scenery) Checkpoints

| Checkpoint | LingoJudge Score | Improvement | Status |
|------------|------------------|-------------|---------|
| 200 | 48.8% | baseline | ✅ Complete |
| 400 | **51.4%** | +2.6% | ✅ Complete |
| 600 | TBD | ? | 🔄 Running |
| 800 | TBD | ? | ⏳ Pending |
| 1000 | TBD | ? | ⏳ Pending |

**Baseline Comparison:**
- GPT-4V (LingoQA paper): 59.6%
- Human performance: 96.6%
- Our checkpoint-400: 51.4% (86% of GPT-4V performance)

**Training Progress:**
- Steps completed: 1,000 / 9,090 (11%)
- Training paused for checkpoint evaluation
- Resume after identifying best checkpoint

---

## 🧪 Next Steps & Roadmap

### Immediate (Today/Tomorrow)
- [x] Evaluate checkpoint-400 → **51.4%** ✅
- [ ] Evaluate checkpoint-600 → 🔄 In progress (30 min remaining)
- [ ] Evaluate checkpoint-800
- [ ] Evaluate checkpoint-1000
- [ ] Generate comparison reports for all checkpoints
- [ ] Identify best checkpoint (likely 800 or 1000 based on trend)

### Short-term (Next 3-7 days)
- [ ] Train on Action+Scenery combined using Experience Replay strategy
- [ ] Evaluate on both Scenery AND Action test sets
- [ ] Compare separate vs unified adapter performance
- [ ] Update thesis with Action+Scenery results

### Medium-term (Next 1-2 weeks)
- [ ] **Option A:** Expand to multi-task (VQA + Detection + Segmentation)
- [ ] **Option B:** Focus on perfecting VQA on both subsets
- [ ] Create final visualizations and demos
- [ ] Write comparative analysis with LingoQA paper

### Long-term (Thesis Completion)
- [ ] Comprehensive evaluation on all tasks
- [ ] Performance comparison with baselines
- [ ] Final thesis write-up
- [ ] Defense preparation

---

## 💡 Key Insights & Lessons Learned

### Technical Insights
1. **Checkpoint-400 > Checkpoint-200** - Model continues improving with training
2. **First inference takes 20-30 minutes** - torch compilation overhead
3. **Experience replay is essential** - for multi-domain training without forgetting
4. **LoRA adapters are composable** - can merge or switch for multi-task systems
5. **LingoQA Scenery vs Action** - Complementary tasks (perception vs reasoning)

### Dataset Insights
- **LingoQA Scenery:** 3.5K videos, 267.8K QA pairs (fine-grained perception)
- **LingoQA Action:** 24.5K videos, 152.5K QA pairs (driving behavior reasoning)
- **Evaluation:** 1,000 samples, scored with LingoJudge (0.95 correlation with human)

### Training Insights
- **Batch size:** 1 per GPU (memory constrained)
- **Gradient accumulation:** 32 steps
- **Learning rate:** 5e-5 (initial), 5e-6 (continual)
- **Checkpoint frequency:** Every 200 steps (~2 hours)

---

## 🚨 Common Issues & Solutions

### Issue 1: Evaluation Appears Stuck
**Symptom:** No CSV output after 30+ minutes
**Cause:** First inference compilation takes 20-30 minutes
**Solution:** Wait patiently - check GPU activity, it's working!

### Issue 2: PEFT Loading Error
**Symptom:** `ValueError: Cannot load adapter ... from ...`
**Cause:** Loading merged checkpoint with `PeftModel.from_pretrained()`
**Solution:** Use `AutoPeftModelForCausalLM.from_pretrained()` for merged checkpoints

### Issue 3: Catastrophic Forgetting
**Symptom:** New task training degrades previous task performance
**Cause:** LoRA alone doesn't prevent forgetting
**Solution:** Use Experience Replay (50-50 sampling) or separate adapters

### Issue 4: Out of Memory (OOM)
**Symptom:** CUDA OOM during training
**Solution:**
- Reduce batch size to 1
- Increase gradient accumulation steps
- Use 4-bit quantization (BitsAndBytes)

---

## 📞 Quick Commands Reference

### Check VQA Evaluation Status
```bash
# Check if checkpoint-600 completed
ls -lh /home/ubuntu/vqa_full_eval_results/predictions_ckpt600_full.csv

# Check running process
ps aux | grep eval_lingoqa_fixed

# Check GPU usage
nvidia-smi

# Check log
tail -50 /home/ubuntu/eval_remaining.log
```

### Score a Checkpoint with LingoJudge
```bash
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility
python evaluate.py \
    --predictions_path /home/ubuntu/vqa_full_eval_results/predictions_ckpt400_full.csv \
    --batch_size 16
```

### Generate Comparison Report
```bash
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility
python /home/ubuntu/generate_comparison_report.py 600
```

### Resume Training from Checkpoint
```bash
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility
cd /home/ubuntu/vlm-autonomous-mobility/tasks/vqa
python train_improved.py --resume_from_checkpoint /data2/.../checkpoint-400
```

---

## 📚 File Locations Quick Reference

### Scripts
- Train VQA: `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/train_improved.py`
- Evaluate VQA: `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/eval_lingoqa_fixed.py`
- LingoJudge: `/home/ubuntu/vlm-autonomous-mobility/tasks/vqa/evaluate.py`
- Generate Report: `/home/ubuntu/generate_comparison_report.py`
- Eval Script: `/home/ubuntu/eval_remaining_checkpoints.sh`

### Data
- Scenery Train: `/data/lingoqa/train.csv` (148,506 samples)
- Scenery Eval: `/data/lingoqa/eval_index.csv` (1,000 samples)
- Action Train: `/data/lingoqa/action_train.csv` (if exists)
- Images: `/data/lingoqa/evaluation/images/`

### Checkpoints
- VQA Checkpoints: `/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa/`
- Talk2Car Checkpoints: `/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-talk2car/`

### Results
- VQA Results: `/home/ubuntu/vqa_full_eval_results/`
- Logs: `/home/ubuntu/eval_remaining.log`

---

## 🔄 Update History

**October 26, 2025 - 17:55 UTC**
- Action adapter training COMPLETE (stopped at checkpoint-1200)
- Evaluated Action checkpoint-400: 46.0% LingoJudge
- Evaluated Action checkpoint-600: 49.2% LingoJudge (+3.2% improvement)
- Started sequential evaluation of checkpoints 800, 1000, 1200 (~7 hours)
- Fixed CUDA OOM issue by switching from parallel to sequential evaluation
- Running in tmux session `action_eval` for overnight monitoring
- Created evaluation scripts: evaluate_action_sequential.sh, generate_action_comparison_reports.py

**October 24, 2025 - 16:30 UTC**
- Created PROJECT_INDEX.md as master navigation
- Documented checkpoint-400 results (51.4%)
- Added multi-task LoRA research
- Added continual learning strategies
- Checkpoint-600 evaluation in progress

**October 24, 2025 - 13:00 UTC**
- Evaluated checkpoint-200 (48.8%)
- Generated comparison reports
- Updated LingoQA baseline research

**October 23, 2025**
- Started VQA training on LingoQA Scenery
- Paused training at checkpoint-1000 for evaluation

**October 22, 2025**
- Completed Talk2Car object referral task
- Final score: 78.26% AP@50

---

## 💼 Contact & Support

**Project Repository:** `/home/ubuntu/vlm-autonomous-mobility/`
**Environment:** `vlm-mobility` (conda)
**GPU:** NVIDIA L40 (46GB VRAM)
**OS:** Ubuntu 22.04
**CUDA:** 12.8

**For questions, refer to:**
- MASTER_THESIS_REPORT.md - Complete project details
- CODE_CHANGES_DOCUMENTATION.md - Code modifications
- Research documents - Multi-task & continual learning strategies

---

**Last Updated:** October 26, 2025, 17:55 UTC
**Next Update:** After checkpoint 800/1000/1200 evaluations complete (~7 hours)
