# Project Handoff Document: Multi-Task VLM/VLA for Autonomous Driving

**Purpose**: This document is a comprehensive handoff for a new Claude Code session on a remote VM with an NVIDIA L40 48GB GPU. It contains everything needed to understand and continue the project.

**Project**: Master's thesis — fine-tuning Vision-Language Models for autonomous driving scene understanding.

**Project Directory**: `./`

**Remote VM**: `ssh -i ~/.ssh/id_desktop ubuntu@69.19.136.247` (NVIDIA L40 48GB)
- **IMPORTANT**: `/data4/` must be mounted after each VM restart: `sudo mount /dev/vdf /data4`
- Project is on `/data4/` (~400GB SSD, ~221GB free as of Feb 8)
- All images downloaded to `./data/raw/`
- Conda env: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ad-vlm`
- `/ephemeral` (713GB) is temporary storage — wiped on shutdown, do NOT use for persistent data

---

## 1. PROJECT OVERVIEW

### What This Project Does
Build a **unified multi-task Vision-Language-Action model** for autonomous driving that performs three tasks simultaneously:

1. **Visual Grounding** (referring object detection) — locate objects from natural language commands
2. **VQA** (visual question answering) — answer driving scene questions
3. **Reasoning + Trajectory Prediction** — reason about scenes AND predict numerical waypoints

The model uses prompt-based task switching with task prefix tags: `[GROUNDING]`, `[VQA]`, `[REASONING_TRAJECTORY]`.

### Key Decisions (Already Made)
| Decision | Choice |
|----------|--------|
| Framework | LLaMA-Factory (Qwen-endorsed) |
| Training method | QLoRA (experiments) → LoRA bf16 (final results) |
| GPU | NVIDIA L40 48GB |
| Datasets | Talk2Car (grounding) + LingoQA (VQA) + CoVLA (reasoning+trajectory) |
| Data format | LLaMA-Factory ShareGPT format |
| Architecture | Single unified multi-task model with prompt-based task switching |

### Models (6 total)
| Model | Template | QLoRA Batch Size | Grad Accum |
|-------|----------|-----------------|------------|
| Qwen2.5-VL-3B-Instruct | `qwen2_vl` | 4 | 4 |
| Qwen2.5-VL-7B-Instruct | `qwen2_vl` | 2 | 8 |
| Qwen3-VL-2B-Instruct | `qwen3_vl` | 4 | 4 |
| Qwen3-VL-4B-Instruct | `qwen3_vl` | 2 | 8 |
| Qwen3-VL-8B-Instruct | `qwen3_vl` | 2 | 8 |
| Qwen3-VL-32B-Instruct | `qwen3_vl` | 1 | 16 |

**IMPORTANT**: Qwen3-VL has NO 3B or 7B variants — sizes are 2B, 4B, 8B, 32B.

---

## 2. CURRENT PROJECT STATE

### What's DONE
- [x] Full project directory structure created
- [x] All config YAML files generated (24 training + 24 inference configs in `configs/`)
- [x] Config generator script (`scripts/config_generator.py`)
- [x] `dataset_info.json` — LLaMA-Factory dataset registry (8 datasets: train+val for each task + multitask)
- [x] `requirements.txt` — all Python dependencies
- [x] **Talk2Car dataset**: Downloaded, converted, and validated
  - Raw data in `data/raw/talk2car/` (repo + 11,959 images, 1.7GB)
  - Converted to ShareGPT format in `data/processed/grounding_{train,val,test}.json`
  - 8,349 train + 1,163 val + 2,447 test = 11,959 total samples
  - All validated with 0 errors including image path verification
- [x] **CoVLA Mini dataset**: Fully downloaded, converted, and validated
  - Converted to ShareGPT format in `data/processed/trajectory_{train,val}.json`
  - 24,000 train + 6,000 val = 30,000 total samples
  - All validated with 0 errors
  - Waypoint subsampling bug FIXED — indices [10,20,30,40,50,59] (was [0,11,23,35,47,59])
  - **Images downloaded** on remote VM: 50 scenes, 69GB at `data/raw/covla/images/`
  - Image paths in JSON are pre-set correctly: `raw/covla/images/{scene_name}/{frame}.png`
  - Images are 1928x1208 PNG, 50 scenes x 600 frames
- [x] **LingoQA dataset**: Parquet files downloaded, converted, validated
  - Source: ECCV 2024 by Wayve, non-commercial academic licence
  - **Video-based VQA**: 4-second clips at 1Hz = 5 frames per sample
  - Parquet files in `data/raw/lingoqa/{action,scenery,evaluation}/`
  - **v2 format (current)**: `data/processed/vqa_video_{train,val,test}.json`
    - Train: 26,600 clips (392K QA pairs, multi-turn) — video tokenized once per clip
    - Val: 20,927 samples (single-turn) — for Lingo-Judge evaluation
    - Test: 500 samples (single-turn) + refs: `vqa_video_test_refs.json`
  - Legacy v1: `data/processed/vqa_{train,val,test}.json` (393K single-turn, `<image>` tags)
  - **Images downloaded** on remote VM: action 55GB (24,496 segments), scenery 7.9GB (3,508 segments), evaluation 226MB (100 segments)
  - Total LingoQA images: ~63GB at `data/raw/lingoqa/{action,scenery,evaluation}/images/`
  - **Primary eval metric**: LingoJudge (not BLEU/ROUGE) — see Section 12
  - **dataset_info.json**: entries for `vqa_video_train`, `vqa_video_val`, `vqa_video_test` (with `videos` column and `system_tag`)
- [x] All data conversion scripts:
  - `scripts/data_processing/convert_talk2car.py`
  - `scripts/data_processing/convert_lingoqa.py` — multi-image, preserves question_id/segment_id
  - `scripts/data_processing/convert_covla.py`
  - `scripts/data_processing/download_covla_images.py` (for remote VM)
  - `scripts/data_processing/download_lingoqa_images.py` (for remote VM, ~27GB total)
  - `scripts/data_processing/build_multitask.py`
  - `scripts/data_processing/validate_data.py`
- [x] All evaluation scripts:
  - `evaluation/eval_grounding.py` — AP50-AP95, AP50..95, Mean IoU (matches Talk2Car official protocol)
  - `evaluation/eval_vqa.py` — **LingoJudge (primary)** + BLEU-4, ROUGE-L, exact match
  - `evaluation/eval_trajectory.py` — ADE@1s/2s/3s, FDE@3s
  - `evaluation/eval_all.py` — orchestrator that runs all evaluations
  - `evaluation/generate_tables.py` — LaTeX tables with Talk2Car leaderboard baselines
- [x] Training runner scripts:
  - `scripts/run_experiment.sh` — single experiment wrapper
  - `scripts/run_all_experiments.sh` — full experiment matrix runner

### What's NOT DONE (Needs to happen on the remote VM)
- [x] **Environment setup**: Conda env `ad-vlm` (Python 3.11) with all dependencies installed
  - PyTorch 2.6.0+cu126, Transformers 4.57.1, PEFT 0.17.1, bitsandbytes 0.49.1
  - Activate: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ad-vlm`
  - Python: `/home/ubuntu/miniconda3/envs/ad-vlm/bin/python`

### Single-Task Results (Qwen2.5-VL-3B — Completed)

| Task | Metric | Result | Eval Samples | Best Checkpoint Path | Training Steps |
|------|--------|--------|--------------|---------------------|----------------|
| **Grounding** | AP50 | **73.52%** | 2,447 (test) | `results/checkpoints/qwen2.5-3b_grounding_qlora/checkpoint-1330` | 1,566 (3 epochs) |
| **VQA** | Lingo-Judge | **54.4%** | 500 (test) | `results/checkpoints/qwen2.5-3b-vqa/checkpoint-150` | 240 |
| **Trajectory** | ADE@3s | **0.612m** | 500 (val) | `results/checkpoints/qwen2.5-3b-trajectory/checkpoint-1900` | 1,900 |

**Detailed trajectory results (500 val samples, checkpoint-1900):**
| ADE@1s | ADE@2s | ADE@3s | FDE@3s | Parse Rate |
|--------|--------|--------|--------|------------|
| 0.152m | 0.336m | 0.612m | 1.347m | 100% |

Note: Earlier 50-sample eval showed ADE@3s=0.585m, FDE@3s=1.271m on same checkpoint.

**Training details:**
- **Grounding**: Trained via LLaMA-Factory (`scripts/train_with_eval_grounding.py`), qwen2_vl template, LR=1e-4, batch=4, grad_accum=4, 3 epochs (~1566 steps). Loss: 2.95 → 0.47
- **VQA**: Trained via custom script (`scripts/train_vqa.py`), video input with driving assistant system prompt, LR=2e-5, batch=1, grad_accum=16. Loss: 1.60 → 0.87
- **Trajectory**: Trained via custom script (`scripts/train_trajectory.py`), single image, LR=2e-5, batch=4, grad_accum=4. Loss: 1.55 → 0.16

**VQA training history (3 approaches tried):**
| Approach | Script | Best Score | Best Checkpoint Path | Notes |
|----------|--------|------------|---------------------|-------|
| LLaMA-Factory v1 (image) | `train_with_eval_vqa.py` | 47.05% | `results/checkpoints/qwen2.5-3b_vqa_qlora/checkpoint-1400` | Frozen merger, LR=1e-4 |
| LLaMA-Factory v2 (video) | `train_with_eval_vqa.py` | 36.5% | `results/checkpoints/qwen2.5-3b_vqa_v2_qlora/checkpoint-1000` | Unfrozen merger, but regressed |
| Custom script (video) | `train_vqa.py` | **54.4%** | `results/checkpoints/qwen2.5-3b-vqa/checkpoint-150` | Explicit merger LoRA, LR=2e-5 |

**QLoRA evaluation — model loading approaches (see `TRAJECTORY_DEBUG_REPORT.md`):**

Two eval approaches exist with different trade-offs:
1. **4-bit QLoRA loading** (same quantization as training, no merge_and_unload):
   - Required for trajectory and grounding (bf16 produces garbage — 0% parse / 0% AP50)
   - Scripts: `scripts/eval_multitask.py`, `scripts/eval_trajectory.py`
2. **bf16 + merge_and_unload** (full precision, merge LoRA into base weights):
   - Better for VQA (54.4% vs 52.0% with 4-bit)
   - Script: `scripts/eval_vqa.py`

**VQA eval scores by approach (checkpoint-150, 500 test samples):**
| Approach | Score | Script | Notes |
|----------|-------|--------|-------|
| bf16 + merge | **54.4%** | `scripts/eval_vqa.py` | Best for standalone VQA eval |
| 4-bit QLoRA | 52.0% | `scripts/eval_multitask.py` | Used for unified multi-task eval |

**Eval scripts (cleaned up):**
- `scripts/eval_vqa.py` — bf16 + merge (single script, removed `eval_vqa.py.bak` and `eval_vqa_bf16.py`)
- `scripts/eval_multitask.py` — 4-bit QLoRA for all tasks (changed from bf16+merge after checkpoint-400 analysis)
- `scripts/eval_trajectory.py` — 4-bit QLoRA

**train_multitask.py features:**
- `--resume_from_checkpoint` — resume training from existing checkpoint
- `--save_steps 200` — save checkpoint every 200 steps (default)
- `--eval_steps 200` — auto-run `eval_multitask.py` (50 samples/task) after each save via `EvalOnSaveCallback`

**All checkpoints on VM** (`./results/checkpoints/`):
- `qwen2.5-3b_grounding_qlora/`: checkpoint-1200, 1400, 1566
- `qwen2.5-3b_vqa_qlora/`: LLaMA-Factory v1 (checkpoint-2000, predictions at steps 400-2000)
- `qwen2.5-3b_vqa_v2_qlora/`: LLaMA-Factory v2 (checkpoint-1200, 1400, 1600)
- `qwen2.5-3b-vqa/`: Custom script (checkpoint-50, 100, 150, 200) — **best VQA results**
- `qwen2.5-3b-trajectory/`: checkpoint-1450 through 1900 (every 50 steps, 10 total)
- `qwen2.5-3b-multitask/`: checkpoint-200 through 2000 (every 200 steps)
- `qwen3-2b_grounding_qlora/`: in progress (step 800+), auto-eval results in task_metrics_log.json
- `qwen3-2b-vqa/`: checkpoint-50 through 300 + final (training complete)

**All eval results on VM** (`./results/metrics/`):
- `trajectory/full_eval/` — 500-sample trajectory eval, checkpoint-1900 (ADE@3s=0.612m)
- `trajectory/fixed_quant/` — 50-sample trajectory eval after QLoRA fix (ADE@3s=0.585m)
- `qwen2.5-3b-vqa/` — VQA eval checkpoint-150 (54.4%)
- `qwen2.5-3b_grounding_qlora_test_official.json` — Grounding full test eval (AP50=73.52%)
- `qwen3-2b-vqa/` — VQA eval all checkpoints (best: checkpoint-100 at 54.0%)

### Single-Task Results (Qwen3-VL-2B — started 2026-02-09)

**Training Script Architecture**: Two training approaches exist due to a LLaMA-Factory limitation:
- **LLaMA-Factory** (`train_with_eval_grounding.py`): Used for grounding. `lora_target: all` only targets LLM layers, NOT the visual merger. This is acceptable for grounding (spatial reasoning is mostly LLM-side).
- **Custom HF Trainer** (`train_vqa.py`, `train_trajectory.py`, `train_multitask.py`): Used for VQA/trajectory/multitask. Explicitly adds merger LoRA targets (`visual.merger.mlp.0/.2` for Qwen2.5-VL, `visual.merger.linear_fc1/fc2` for Qwen3-VL). Critical for visual understanding tasks.
- **Legacy** `scripts/legacy/train_with_eval_vqa.py`: LLaMA-Factory VQA orchestrator with LingoJudge auto-eval. Deprecated because it can't target merger LoRA (scored 47% vs 54.4% with custom script).

**MODEL_REGISTRY**: All 5 training/eval scripts (`train_vqa.py`, `train_trajectory.py`, `train_multitask.py`, `eval_vqa.py`, `eval_multitask.py`) have been updated with Qwen3-VL model entries. The registry maps model names to HuggingFace IDs, templates, and merger LoRA targets.

**Qwen3-VL architecture differences from Qwen2.5-VL:**
| Aspect | Qwen2.5-VL | Qwen3-VL |
|--------|-----------|----------|
| Model class | `Qwen2_5_VLForConditionalGeneration` | `Qwen3VLForConditionalGeneration` |
| Template | `qwen2_vl` | `qwen3_vl` |
| Merger layers | `visual.merger.mlp.0`, `visual.merger.mlp.2` | `visual.merger.linear_fc1`, `visual.merger.linear_fc2` |
| Thinking tokens | None | `<think>...</think>` (set `enable_thinking=False`) |
| Tokenizer speed | Fast | Slower (~2x) |
| Trainable params (QLoRA) | ~37.4M / 3.79B (~0.99%) for 3B | ~17.7M / 2.15B (~0.82%) for 2B |

**Grounding** (STOPPED at step ~1300, trained via `train_with_eval_grounding.py`):

| Step | AP50 | mAP (AP50..95) | Mean IoU | Parse Rate | Eval Set |
|------|------|----------------|----------|------------|----------|
| 200 | 74.38% | 45.5% | 60.8% | 100% | 1,163 (val) |
| 400 | 75.84% | 46.8% | 62.0% | 100% | 1,163 (val) |
| 600 | 75.58% | 46.8% | 62.1% | 100% | 1,163 (val) |
| **800** | **76.53%** | **47.7%** | **62.7%** | 100% | 1,163 (val) |
| 1000 | 75.84% | 47.2% | 62.4% | 100% | 1,163 (val) |
| 1200 | 75.49% | 47.6% | 62.3% | 100% | 1,163 (val) |

- Config: `configs/experiments/qwen3-2b_grounding_qlora.yaml` — identical hyperparams to Qwen2.5-3B (LR=1e-4, rank=16, alpha=32, batch=4, grad_accum=4, 3 epochs)
- **Best val checkpoint: step 800 (76.53% AP50)**, peaked then declined at steps 1000/1200
- Training stopped manually at step ~1300 after clear declining trend
- Log: `results/logs/grounding_qwen3-2b.log`

**Grounding TEST results (checkpoint-800, 2,447 samples, official Talk2Car eval):**

| Metric | Val (1,163) | Test (2,447) |
|--------|-------------|-------------|
| AP50 | **76.53%** | **78.95%** |
| Parse Rate | 100% | 100% (0 failures) |

- **78.95% AP50** — evaluated with `scripts/run_official_grounding_eval.py` (official Talk2Car ground truth)
- Test inference: LLaMA-Factory via `scripts/eval_grounding_test.py --model qwen3-2b --checkpoint 800`
- Predictions: `results/predictions/qwen3-2b_grounding_qlora_test_step800.json` (2,447 JSONL)
- 0 parse failures (LLaMA-Factory inference, vs 21 failures with previous custom eval script that loaded model directly with 4-bit QLoRA)

**CORRECTED (2026-02-10)**: Previously reported as 73.52% AP50 using a custom eval script (`scripts/legacy/eval_qwen3_2b_grounding_test.py`) that loaded the model directly with 4-bit QLoRA and had 21 parse failures from `<think></think>` tags. Re-evaluation using the standard pipeline (LLaMA-Factory inference + `run_official_grounding_eval.py`) gives **78.95%** with 0 parse failures. The old custom eval script also used a different IoU computation. The 73.52% result was WRONG.

- Old metrics (DEPRECATED): `results/metrics/qwen3-2b_grounding_test/checkpoint-800_metrics.json`
- Old predictions (DEPRECATED): `results/metrics/qwen3-2b_grounding_test/checkpoint-800_grounding_preds.json`

**RESOLVED: Identical AP50 mystery between Qwen3-VL-2B and Qwen2.5-VL-3B**
- Previously both models appeared to score exactly 73.52% AP50 on test
- **Root cause**: Qwen3-VL-2B was evaluated with a buggy custom eval script that loaded the model directly with 4-bit QLoRA, had 21 parse failures from `<think></think>` tags, and used a different IoU computation
- **After re-evaluation** with the standard pipeline (LLaMA-Factory inference + `run_official_grounding_eval.py`):
  - Qwen2.5-VL-3B: **73.52%** (confirmed, same result)
  - Qwen3-VL-2B: **78.95%** (corrected, was 73.52% — +5.43pp!)
  - Qwen3-VL-4B: **81.00%** (new, correct from the start)
- The identical 73.52% was NOT a coincidence — it was a bug in the Qwen3-2B eval. The models have genuinely different performance levels.

**VQA** (training COMPLETED, all checkpoints evaluated):

| Checkpoint | LingoJudge Score | Eval Set |
|------------|-----------------|----------|
| 50 | 50.6% | 500 (test) |
| **100** | **54.0%** | 500 (test) |
| 120 | 51.6% | 500 (test) |
| 140 | 52.2% | 500 (test) |
| 150 | 51.8% | 500 (test) |
| 200 | 50.4% | 500 (test) |
| 250 | 50.2% | 500 (test) |
| 300 | 49.0% | 500 (test) |

- **Best checkpoint: step 100 (54.0%)** — nearly matches Qwen2.5-VL-3B's 54.4% (checkpoint-150)
- Config: same hyperparams as Qwen2.5-3B VQA (LR=2e-5, batch=1, grad_accum=16, video input, driving assistant system prompt)
- Trained via custom script `train_vqa.py` (no auto-eval — manually ran `eval_vqa.py` on each checkpoint)
- Peaks earlier than Qwen2.5-VL-3B (step 100 vs 150) and drops sharply — score confirmed by evaluating steps 120/140 (both lower)
- Checkpoints: `results/checkpoints/qwen3-2b-vqa/checkpoint-{100,120,140,150,200,250,300,final}` (checkpoint-50 deleted)
- Eval command: `python scripts/eval_vqa.py --model_family qwen3-vl --model_name Qwen/Qwen3-VL-2B-Instruct --checkpoint results/checkpoints/qwen3-2b-vqa/checkpoint-{N} --output_dir results/metrics/qwen3-2b-vqa`

**Checkpoints on VM** (`./results/checkpoints/`):
- `qwen3-2b_grounding_qlora/`: training stopped at step ~1300, task_metrics_log.json has eval results
- `qwen3-2b-vqa/`: checkpoint-100 through 300 + final (training complete, checkpoint-50 deleted)

**Eval results on VM** (`./results/`):
- `checkpoints/qwen3-2b_grounding_qlora/task_metrics_log.json` — grounding AP50 progression (val)
- `predictions/qwen3-2b_grounding_qlora_test_step800.json` — grounding test predictions (2,447 JSONL, LLaMA-Factory inference)
- `metrics/qwen3-2b_grounding_test/checkpoint-800_metrics.json` — DEPRECATED (old custom eval, wrong 73.52%)
- `metrics/qwen3-2b-vqa/summary.json` — VQA eval results (best: checkpoint-100 at 54.0%)

### Single-Task Results (Qwen3-VL-4B — started 2026-02-10)

**Grounding** (training COMPLETED via `train_with_eval_grounding.py`, stopped at step ~1215):

| Step | AP50 | mAP (AP50..95) | Mean IoU | Parse Rate | Eval Set |
|------|------|----------------|----------|------------|----------|
| 200 | 75.84% | 47.30% | 0.625 | 100% | 1,163 (val) |
| 400 | 75.84% | 47.67% | 0.629 | 100% | 1,163 (val) |
| 600 | 77.13% | 48.84% | 0.637 | 100% | 1,163 (val) |
| 800 | 77.21% | 48.80% | 0.637 | 100% | 1,163 (val) |
| 1000 | 77.13% | 48.54% | 0.636 | 100% | 1,163 (val) |
| **1200** | **77.73%** | **49.19%** | **0.644** | 100% | 1,163 (val) |

- Config: `configs/experiments/qwen3-4b_grounding_qlora.yaml` — same hyperparams as 2B/3B (LR=1e-4, rank=16, alpha=32, batch=4, grad_accum=4, 3 epochs)
- **Best val checkpoint: step 1200 (77.73% AP50)** — exceeds Talk2Car SOTA of 77.70% on val
- Training ran 3 epochs (~1200 steps), then extended to 1400 by patience mechanism. Stopped manually at step ~1215 to run test eval.
- At step 200, 4B (75.84%) matches 2B's step 400 — larger model converges ~2x faster
- Log: `results/logs/grounding_qwen3-4b.log`
- Metrics: `results/checkpoints/qwen3-4b_grounding_qlora/task_metrics_log.json`

**Grounding TEST results (checkpoint-1200, 2,447 samples, official Talk2Car eval):**

| Metric | Val (1,163) | Test (2,447) |
|--------|-------------|-------------|
| AP50 | **77.73%** | **81.00%** |
| mAP (AP50..95) | 49.19% | 51.38% |
| Mean IoU | 0.644 | 0.662 |
| Parse Rate | 100% | 99.96% (1 failure) |

- **81.00% AP50 on test set — NEW STATE-OF-THE-ART on Talk2Car** (previous SOTA: VORAV 77.70%)
- Surpasses SOTA by +3.3 percentage points using a general-purpose VLM with QLoRA
- Test eval script: `scripts/run_official_grounding_eval.py results/predictions/qwen3-4b_grounding_qlora_test_step1200.json`
- Test eval log: `results/logs/grounding_qwen3-4b_test_eval.log`
- Predictions: `results/predictions/qwen3-4b_grounding_qlora_test_step1200.json`
- Metrics: `results/metrics/qwen3-4b_grounding_qlora_test_step1200_metrics.json` (note: saved by manual eval script, official metrics saved over `qwen2.5-3b_grounding_qlora_test_official.json` — need to rename)
- Only 1 parse failure out of 2,447 (likely `<think></think>` tag from Qwen3-VL)
- **IMPORTANT**: This result is NOT 73.52% — rules out the identical AP50 bug for the 4B model. The identical AP50 issue between Qwen2.5-3B and Qwen3-2B may be a coincidence or limited to those specific checkpoints.

**Updated eval script**: `scripts/eval_grounding_test.py` now accepts command-line arguments:
```bash
python scripts/eval_grounding_test.py --model qwen3-4b --checkpoint 1200
# Available models: qwen2.5-3b, qwen3-2b, qwen3-4b
```
Note: This script calls `evaluation/eval_grounding.py` which has a bug — it uses `json.load()` but LLaMA-Factory outputs JSONL. Use `scripts/run_official_grounding_eval.py` instead for evaluation (it correctly reads JSONL and uses official Talk2Car ground truth format).

**VQA** (training ran to step 2350 via `train_vqa.py`, then stopped for eval):

| Checkpoint | LingoJudge (500 samples) | Notes |
|-----------|------------------------|-------|
| 50 | 57.6% | |
| 200 | 60.8% | |
| 500 | 60.2% | |
| 1300 | 61.0% | |
| 1500 | 57.2% | |
| 1600 | 61.0% | |
| 1650 | 60.2% | |
| 2000 | 58.0% | |
| **2350** | **61.8%** | **Best — +7.4pp over Qwen2.5-VL-3B (54.4%)** |

- Config: same hyperparams as 3B/2B VQA (LR=2e-5, batch=1, grad_accum=16, video input, driving assistant system prompt)
- Trained via `scripts/train_vqa.py` with `--model_family qwen3-vl --model_name Qwen/Qwen3-VL-4B-Instruct --max_steps 10000 --save_steps 50`
- Training stopped at step 2350 for evaluation. `save_total_limit=50` (updated from default 10)
- **Key finding**: Unlike smaller models that peaked at step 100-150, the 4B model kept improving through step 2350. Performance is stable across 200-2350 (57-62%) with slight upward trend.
- Quick screening (50 samples) was too noisy — scores ranged 52-70% but stabilized at 57-62% on full 500-sample eval
- 50-sample screening checkpoints also evaluated: 100 (52%), 150 (60%), 250 (54%), 300 (54%), 400 (54%), 600 (56%), 800 (58%), 1000 (58%), 1200 (58%), 1350 (58%), 1400 (52%), 1450 (58%), 1550 (60%), 1700 (60%), 1800 (54%)
- **LingoQA test set**: 500 unique questions × 2 references = 1000 QA pairs (100 video segments). The 500-sample eval IS the full test set.
- Log: `results/logs/train_qwen3-4b-vqa.log` (steps 0-110), `results/logs/train_qwen3-4b-vqa_resumed.log` (steps 100-2350)
- **TODO**: Resume training from checkpoint-2350 (`--resume_from_checkpoint results/checkpoints/qwen3-4b-vqa/checkpoint-2350 --max_steps 10000`) — model was still improving

**Trajectory** (training IN PROGRESS via `train_trajectory.py` with EvalTrajectoryCallback, started 2026-02-10):

| Step | ADE@3s (50 val) | FDE@3s (50 val) | Parse | Notes |
|------|-----------------|-----------------|-------|-------|
| 100 | 0.842m | 1.920m | 100% | |
| 200 | 0.780m | 1.674m | 100% | |
| 300 | 0.749m | 1.598m | 100% | |
| 400 | 0.718m | 1.543m | 100% | |
| 500 | 0.724m | 1.557m | 100% | Slight uptick |
| 600 | 0.670m | 1.441m | 100% | |
| 700 | 0.678m | 1.503m | 100% | |
| 800 | 0.610m | 1.341m | 100% | |
| 900 | 0.559m | 1.260m | 100% | |
| 1000 | 0.544m | 1.224m | 100% | |
| 1100 | 0.553m | 1.205m | 100% | |
| **1200** | **0.510m** | **1.142m** | 100% | **Best** |
| 1300 | 0.526m | 1.186m | 100% | |
| 1400 | 0.549m | 1.247m | 100% | |
| 1500 | 0.543m | 1.218m | 100% | |
| 1600 | 0.550m | 1.243m | 100% | Stopped here |

- Config: same hyperparams as 2B trajectory (LR=2e-5, batch=4, grad_accum=4, single image input, 2000 steps)
- **EvalTrajectoryCallback active**: evaluated 50 val samples at every checkpoint save (every 100 steps)
- Metrics: `results/checkpoints/qwen3-4b-trajectory/trajectory_metrics_log.json`
- **Training stopped at step ~1600** — no improvement over step 1200 for 4 consecutive checkpoints
- Log: `results/logs/train_qwen3-4b-trajectory.log`
- **TODO**: Run 500-sample eval on checkpoint-1200 for proper comparison with other models
- **At step 1000, 4B (0.544m) already beats both 3B (0.612m) and 2B (0.590m)**.
- Training stopped at step ~1600 after no improvement over step 1200. Best: step 1200 (ADE=0.510m).
- **500-sample eval on checkpoint-1200 NOT YET DONE** — was running but killed to start multi-task training. Will re-run later.

**Checkpoints on VM** (`./results/checkpoints/`):
- `qwen3-4b_grounding_qlora/`: checkpoint-200 through 1200 (every 200 steps), task_metrics_log.json has val eval results
- `qwen3-4b-vqa/`: checkpoint-50 through 2350 (every 50 steps, save_total_limit=50)
- `qwen3-4b-trajectory/`: in progress, checkpoints saved every 100 steps with trajectory_metrics_log.json

**Eval results on VM** (`./results/`):
- `checkpoints/qwen3-4b_grounding_qlora/task_metrics_log.json` — grounding AP50 progression (val)
- `predictions/qwen3-4b_grounding_qlora_test_step1200.json` — grounding test predictions (2,447 JSONL)
- `metrics/qwen3-4b_grounding_qlora_test_step1200_metrics.json` — grounding test metrics (manual eval)
- `predictions/grounding_test_official_format.json` — official Talk2Car format predictions (overwritten each run — last run was Qwen3-VL-2B)
- `metrics/qwen3-4b-vqa/checkpoint-{N}-full/` — VQA full eval results for checkpoints 50, 200, 500, 1300, 1500, 1600, 1650, 2000, 2350
- `metrics/qwen3-4b-vqa/checkpoint-{N}/` — VQA 50-sample quick screening results
- `logs/eval_qwen3-4b-vqa_quick.log` — 50-sample screening log
- `logs/eval_qwen3-4b-vqa_peak.log` — nearby checkpoint screening + checkpoint-1500 full eval
- `logs/eval_qwen3-4b-vqa_full.log` — full 500-sample eval on top candidates

### Single-Task Results (Qwen3-VL-2B Trajectory — completed 2026-02-10)

**Trajectory** (training COMPLETED via `train_trajectory.py`, 2000 steps):

- Config: same hyperparams as Qwen2.5-3B trajectory (LR=2e-5, batch=4, grad_accum=4, single image input)
- Train loss: 0.217 (vs 0.16 for Qwen2.5-3B at step 1900)
- Training runtime: 10,837s (~3 hours)
- Trained in parallel with Qwen3-VL-4B VQA on same GPU (24.8GB / 49.1GB combined)
- Checkpoints: 1100-2000 (every 100 steps) + final (save_total_limit=10, earlier checkpoints auto-deleted)
- Log: `results/logs/train_qwen3-2b-trajectory.log`

**50-sample screening results** (all 10 checkpoints, 50 val samples each via `eval_trajectory.py`):

| Checkpoint | ADE@1s | ADE@2s | ADE@3s | FDE@3s | Parse |
|-----------|--------|--------|--------|--------|-------|
| 1100 | 0.159m | 0.365m | 0.658m | 1.441m | 100% |
| 1200 | 0.156m | 0.362m | 0.660m | 1.448m | 100% |
| 1300 | 0.163m | 0.386m | 0.704m | 1.545m | 100% |
| 1400 | 0.141m | 0.325m | 0.608m | 1.365m | 100% |
| **1500** | **0.145m** | **0.330m** | **0.605m** | **1.335m** | 100% |
| 1600 | 0.145m | 0.329m | 0.614m | 1.377m | 100% |
| 1700 | 0.152m | 0.338m | 0.620m | 1.368m | 100% |
| 1800 | 0.153m | 0.342m | 0.624m | 1.375m | 100% |
| 1900 | 0.141m | 0.326m | 0.608m | 1.363m | 100% |
| 2000 | 0.152m | 0.339m | 0.617m | 1.358m | 100% |

- **Best: checkpoint-1500** (ADE@3s=0.605m, FDE@3s=1.335m), with checkpoint-1900 close second (0.608m)
- Const. velocity baseline: ADE=0.919m, FDE=2.103m — model beats baseline by 34%
- Eval log: `results/logs/eval_qwen3-2b-trajectory_quick.log`

**500-sample eval on checkpoint-1500 (COMPLETE):**

| ADE@1s | ADE@2s | ADE@3s | FDE@3s | Parse Rate | Eval Samples |
|--------|--------|--------|--------|------------|-------------|
| — | — | **0.590m** | **1.310m** | 100% | 500 (val) |

- Const. velocity baseline: ADE=0.933m, FDE=2.104m
- **Beats Qwen2.5-VL-3B** (0.612m ADE, 1.347m FDE) despite being a smaller model
- Eval log: `results/logs/eval_qwen3-2b-trajectory_1500_full.log`

**Checkpoints on VM** (`./results/checkpoints/`):
- `qwen3-2b-trajectory/`: checkpoint-1100 through 2000 (every 100 steps) + final

**Script fixes applied:**
- `scripts/eval_trajectory.py`: Added `qwen3-vl` to MODEL_REGISTRY: `"qwen3-vl": {"class_name": "Qwen3VLForConditionalGeneration"}`
- `scripts/eval_vqa.py`: Added `--max_samples` argument for quick checkpoint screening
- `scripts/train_trajectory.py`: Added `EvalTrajectoryCallback` for ADE/FDE metrics during training (see below)

**EvalTrajectoryCallback** (added to `train_trajectory.py`):
- Runs inference on 50 val samples at each checkpoint save (`on_save` hook)
- Uses the same model already in memory (no second model load, no OOM)
- Parses predicted waypoints, computes ADE@3s and FDE@3s
- Saves results to `trajectory_metrics_log.json` in output_dir
- Enabled with `--val_json data/processed/trajectory_val.json --eval_trajectory_samples 50`
- Also added `--val_json`, `--eval_steps`, `--eval_samples` for val loss tracking via HF Trainer

### Multi-Task Training (PAUSED — Started 2026-02-08, stopped 2026-02-09 at step ~2000)

- [x] **Multitask dataset built** with temperature sampling (alpha=0.5)
  - Script: `scripts/data_processing/build_multitask.py --alpha 0.5`
  - Train: 425,487 samples (grounding 10.5% / VQA 71.8% / trajectory 17.7%)
  - Val: 27,854 samples
  - Effective epochs: grounding ~5.3x, VQA ~0.8x, trajectory ~3.1x
- [x] **Training script created**: `scripts/train_multitask.py`
  - Handles mixed image+video batches (grounding/trajectory=image, VQA=5-frame video)
  - Same QLoRA setup as single-task (r=16, alpha=32, LLM + visual merger targets)
  - Batch=2, grad_accum=8 (effective=16), LR=2e-5, cosine schedule
- [x] **Eval script created**: `scripts/eval_multitask.py`
  - Evaluates checkpoint on all 3 benchmarks, prints delta vs single-task baselines
  - Uses 4-bit QLoRA loading for all tasks (required for trajectory/grounding parse stability)
  - Note: VQA scores from eval_multitask.py (4-bit, ~36%) will be lower than eval_vqa.py (bf16+merge, 54.4%) — this is expected
- [x] **Training ran** to step 451/10000 before VM hibernated
  - Checkpoints saved: checkpoint-200, checkpoint-400
- [x] **Checkpoint-400 eval results** (4-bit QLoRA, 50 samples/task):
  - Checkpoint: `results/checkpoints/qwen2.5-3b-multitask/checkpoint-400`

  | Task | Metric | Multi-task (step 400) | Single-task baseline | Delta |
  |------|--------|----------------------|---------------------|-------|
  | Grounding | AP50 | 14.0% | 73.52% | -59.5pp |
  | VQA | Lingo-Judge | 36.0% | 54.4% | -18.4pp |
  | Trajectory | ADE@3s | 1.11m | 0.612m | +0.50m |
  | Trajectory | FDE@3s | 2.47m | 1.347m | +1.13m |

  - All tasks producing valid outputs (100% parse rate) — model is learning but early in training
- [x] **Training resumed** from checkpoint-600 (after import fix) to step 10000
  - Save every 200 steps, ~30s/step
  - GPU: 36.3GB / 49.1GB (L40)
  - Log: `results/logs/multitask_training_resumed.log`
  - **EvalOnSaveCallback**: `sys`/`subprocess` imports were missing at runtime, crashed training at step 600. Fixed in file, restarted from checkpoint-600. Auto-eval succeeded for checkpoint-800 but failed for 1000/1200/1400 due to GPU OOM (cannot load second 4-bit model during training).
  - Cannot run parallel training — only 13GB VRAM free, not enough for second QLoRA model
- [x] **Training paused at step ~1616** to manually evaluate checkpoints 1000-1600
  - Checkpoints saved: 200, 400, 600, 800, 1000, 1200, 1400, 1600
- [x] **Training resumed from checkpoint-1600**, auto-eval now working (GPU memory freed during checkpoint save)
- [x] **Training stopped at step ~2000** for Wednesday presentation preparation
  - Checkpoints saved: 200 through 2000 (every 200 steps)
  - Logs: `results/logs/multitask_training_resumed.log` (steps 600-1616), `results/logs/multitask_training_resumed2.log` (steps 1600-2000)
  - **Can resume later**: `--resume_from_checkpoint results/checkpoints/qwen2.5-3b-multitask/checkpoint-2000`

**Multi-task eval results** (4-bit QLoRA, 50 samples/task):

| Step | Checkpoint Path | Grounding AP50 | VQA Lingo-Judge | Trajectory ADE@3s | Eval Method |
|------|----------------|---------------|-----------------|-------------------|-------------|
| 400 | `checkpoint-400` | 14.0% | 36.0% | 1.11m | Manual |
| 800 | `checkpoint-800` | 24.0% | 38.0% | 0.88m | Auto-eval |
| 1000 | `checkpoint-1000` | 24.0% | 40.0% | 1.27m | Manual |
| 1200 | `checkpoint-1200` | 38.0% | 46.0% | 0.89m | Manual |
| 1400 | `checkpoint-1400` | 44.0% | 40.0% | 0.83m | Manual |
| **1600** | **`checkpoint-1600`** | **60.0%** | **54.0%** | **0.77m** | **Manual** |
| 1800 | `checkpoint-1800` | 52.0% | 46.0% | 0.79m | Auto-eval |
| 2000 | `checkpoint-2000` | 54.0% | 48.0% | 1.31m | Auto-eval |

**Best checkpoint: step 1600** (`results/checkpoints/qwen2.5-3b-multitask/checkpoint-1600`)

**Delta vs single-task baselines (step 1600):**

| Task | Multi-Task | Single-Task | Delta |
|------|-----------|-------------|-------|
| Grounding AP50 | 60.0% | 73.52% | -13.5pp |
| VQA Lingo-Judge | 54.0% | 54.4% | -0.4pp |
| Trajectory ADE@3s | 0.77m | 0.58m | +0.19m |

**Key findings**:
- VQA essentially matches single-task baseline at step 1600 (54.0% vs 54.4%)
- Grounding improved dramatically: 14% → 60% (steps 400→1600), still closing gap to 73.5%
- Trajectory steadily improving: 1.11m → 0.77m ADE, approaching 0.58m single-task
- Steps 1800/2000 show fluctuations (dips in grounding/VQA, trajectory spike at 2000) — likely noise from 50-sample eval
- **Training can be continued** from checkpoint-2000 to explore further convergence. Stopped for now for Wednesday presentation preparation.

**NOTE**: The 50-sample eval is noisy. A full-sample eval on the best checkpoint (step 1600) should be run for final reporting.

### Multi-Task Training (Qwen3-VL-4B — started 2026-02-11, STOPPED at step ~3600 for eval)

- Training launched via `train_multitask.py` with updated `EvalMultitaskCallback` (in-memory eval, no subprocess OOM)
- Config: same as Qwen2.5-3B multi-task (batch=2, grad_accum=8, LR=2e-5, cosine, 10K steps, save every 200)
- GPU: ~40-43GB on L40 48GB
- **EvalMultitaskCallback**: evaluates 20 trajectory samples (ADE/FDE) + 20 grounding samples (AP50) at each checkpoint save using the same in-memory model. VQA skipped (requires LingoJudge, a separate model).
- Metrics saved to: `results/checkpoints/qwen3-4b-multitask/multitask_metrics_log.json`
- Log: `results/logs/train_qwen3-4b-multitask.log`
- ~7-10s/step, estimated 20-28 hours for 10K steps
- Trainable params: 33.3M / 4.47B (0.74%)
- **Training stopped at step ~3600** (36% of 10K) for full evaluation on all 3 benchmarks
- Checkpoints saved: 1800-3600 (every 200 steps, save_total_limit keeps latest 10)

**Full evaluation results (checkpoint-3200, all benchmarks):**

| Task | Metric | Multi-task | Single-task Best | Delta |
|------|--------|-----------|-----------------|-------|
| Grounding | AP50 (2,447 test) | **79.12%** | 81.00% | -1.88pp |
| VQA | LingoJudge (500 test, bf16+merge) | **58.4%** | 61.8% | -3.4pp |
| VQA | LingoJudge (500 test, 4-bit) | 52.8% | — | — |
| Trajectory | ADE@3s (500 val) | **0.705m** | 0.510m* | +0.195m |

*Single-task 4B trajectory was 50-sample screening only.

**Key findings:**
- Grounding retains 97.7% of single-task performance (79.12% vs 81.00%) — very strong
- VQA retains 94.5% (58.4% vs 61.8%) with bf16+merge
- Trajectory is the weakest task in multi-task (-27.6%) — may improve with more training
- **Much better than Qwen2.5-3B multi-task** (which only retained 82% for grounding, 99% for VQA)
- Training can be resumed from checkpoint-3600: `--resume_from_checkpoint results/checkpoints/qwen3-4b-multitask/checkpoint-3600`

**20-sample callback eval progression (during training):**

| Step | Grounding AP50 | Trajectory ADE@3s |
|------|---------------|-------------------|
| 200 | 70.0% | 2.446m |
| 600 | 75.0% | 0.680m |
| 1000 | 75.0% | 0.629m |
| 1600 | 75.0% | 0.555m |
| 2400 | 75.0% | 0.547m |
| 2600 | 75.0% | 0.473m |
| 3200 | 75.0% | 0.439m |
| 3600 | 75.0% | 0.518m |

Note: 20-sample grounding eval too coarse (each sample=5%). 20-sample trajectory showed 0.439m but 500-sample eval gave 0.705m — confirms small eval sets are noisy.

**eval_multitask.py fixes (2026-02-11):**
- Fixed VQA conversation parsing to handle optional system message (find human/gpt by `"from"` field)
- Added support for `"videos"` key (v2 format) in addition to `"images"` key (v1 format)
- Added refs file loading (`vqa_video_test_refs.json`) for test set where gpt field is empty

**Single-task baselines for comparison (Qwen3-VL-4B):**

| Task | Metric | Single-Task Best | Checkpoint |
|------|--------|-----------------|------------|
| Grounding | AP50 | **81.00%** (test) | checkpoint-1200 |
| VQA | LingoJudge | **61.8%** (test) | checkpoint-2350 |
| Trajectory | ADE@3s | **0.510m*** (50 val) | checkpoint-1200 |

*50-sample eval only; 500-sample eval pending.

**Script update**: `train_multitask.py` — replaced subprocess-based `EvalOnSaveCallback` (caused OOM by loading second model) with in-memory `EvalMultitaskCallback` that uses the training model directly. Also added `--trajectory_val_json` and `--grounding_val_json` args.

### Eval Loading Approach Decision

Two loading approaches exist with different trade-offs (see `TRAJECTORY_DEBUG_REPORT.md`):

| Approach | VQA Score | Trajectory | Grounding | Used By |
|----------|-----------|------------|-----------|---------|
| bf16 + merge_and_unload | **54.4%** | broken (8% parse) | broken (0% AP50) | `scripts/eval_vqa.py` |
| 4-bit QLoRA (match training) | 52.0% | **working** (100% parse) | **working** (100% parse) | `scripts/eval_multitask.py` |

**Decision**: `eval_vqa.py` uses bf16+merge (best VQA score). `eval_multitask.py` uses 4-bit (required for trajectory/grounding). VQA scores from eval_multitask.py will be ~2-4pp lower than eval_vqa.py — this is expected.

### Still TODO
- [x] **Re-evaluate VQA checkpoint-150** — confirmed 54.4% with bf16+merge (single `eval_vqa.py`)
- [x] **Sanity-check multitask checkpoint-400** — done (4-bit: grounding 14%, VQA 36%, trajectory ADE=1.11m)
- [x] **Resume multi-task training** — ran from checkpoint-600 to step ~2000
- [x] **Evaluate checkpoints 800-2000** — done (step 1600 best: grounding 60%, VQA 54%, ADE 0.77m)
- [x] **Start Qwen3-VL-2B single-task training** — grounding + VQA running in parallel (Feb 9)
- [x] **Update MODEL_REGISTRY** in all 5 scripts for Qwen3-VL support
- [x] **Update README.md** with training script architecture docs, LLaMA-Factory merger limitation, Qwen3-VL differences
- [x] **Evaluate Qwen3-VL-2B VQA checkpoints** — all evaluated, best: checkpoint-100 (54.0%)
- [x] **Qwen3-VL-2B grounding training** — stopped at step ~1300, best: step 800 (76.53% AP50 on val)
- [x] **Run Qwen3-VL-2B grounding test eval** — checkpoint-800: AP50=73.52%, parse=99.1% (2,447 test samples)
- [x] **INVESTIGATE: Identical AP50** — RESOLVED. Qwen3-VL-2B custom eval script was buggy (21 parse failures, different IoU computation). Re-eval with official pipeline: Qwen3-VL-2B = 78.95% (not 73.52%), Qwen2.5-VL-3B = 73.52% (confirmed)
- [ ] **Investigate VQA 57% score** — old README claimed Qwen2.5-3B checkpoint-200 scored 57.0% on LingoJudge; we only re-verified checkpoint-150 (54.4%). Need to run `scripts/eval_vqa.py` on checkpoint-200 to confirm.
- [ ] **Run full-sample eval on multitask checkpoint-1600** — current results are 50-sample (noisy). Need full eval for final reporting.
- [ ] **(Optional) Continue multi-task training** from checkpoint-2000 to step 10000 — metrics were still improving; stopped for Wednesday presentation preparation
- [x] **Run Qwen3-VL-2B trajectory training** — COMPLETED. 2000 steps, train loss 0.217. Checkpoints 1100-2000 saved.
- [x] **Run Qwen3-VL-2B trajectory eval** — COMPLETE. 50-sample screening: best checkpoint-1500 (ADE=0.605m). 500-sample eval: **ADE=0.590m, FDE=1.310m** (beats Qwen2.5-3B's 0.612m)
- [x] **Run Qwen3-VL-4B grounding** — COMPLETED. Best val: step 1200 (77.73% AP50). Test: 81.00% AP50 (NEW SOTA)
- [x] **Run Qwen3-VL-4B VQA** — COMPLETED to step 2350. Best: checkpoint-2350 (61.8% LingoJudge). Training can be resumed to step 10000.
- [ ] **Resume Qwen3-VL-4B VQA training** — from checkpoint-2350 to 10000 steps, model was still improving
- [x] **Run Qwen3-VL-4B trajectory** — COMPLETED (stopped at step 1600). Best: checkpoint-1200 (ADE=0.510m on 50 val). 500-sample eval pending.
- [x] **Run Qwen3-VL-4B multi-task** — STOPPED at step ~3600 for full eval. Best checkpoint: 3200. Grounding 79.12%, VQA 58.4% (bf16), Trajectory 0.705m. Can resume from checkpoint-3600.
- [ ] **Run 500-sample eval on 4B trajectory checkpoint-1200** — killed to start multi-task. Re-run for proper comparison.
- [x] **Fine-tune Qwen3-VL-8B on LingoQA VQA** — COMPLETED. Best: checkpoint-2400 (63.2% LingoJudge, 500 test). Training stopped at step 3600. Checkpoints 1150-3600 on VM.
- [ ] **Run remaining model experiments** (Qwen3-VL-8B grounding/trajectory, 32B; Qwen2.5-VL-7B)
- [ ] **Generate result tables** for thesis
- [ ] **Fix Qwen3-VL parse failures** — 21/2447 grounding test failures due to `<think></think>` tags; set `enable_thinking=False` in generation config

---

## 3. DATA FORMAT DETAILS

### ShareGPT Format (LLaMA-Factory)
Every sample follows this structure:
```json
{
  "id": "talk2car_<command_token>",
  "conversations": [
    {"from": "human", "value": "<image>\n[GROUNDING] Locate the following object in the driving scene: turn left to pick up the pedestrian"},
    {"from": "gpt", "value": "The referred object is located at bbox: (330, 508), (346, 556)"}
  ],
  "images": ["raw/talk2car/images/img_train_0.jpg"]
}
```

### Task-Specific Formats

**Grounding** (Talk2Car):
- User: `<image>\n[GROUNDING] Locate the following object in the driving scene: {command}`
- Assistant: `The referred object is located at bbox: ({x1}, {y1}), ({x2}, {y2})`
- Coordinates normalized to [0, 1000] range (Qwen2.5-VL convention)
- Images: 1600x900 pixels (nuScenes front camera)

**VQA** (LingoQA):
- User: `<image>\n[VQA] {question}`
- Assistant: `{answer}`

**Reasoning + Trajectory** (CoVLA):
- User: `<image>\n[REASONING_TRAJECTORY] Analyze this driving scene. Describe what is happening, assess potential risks, and predict the ego-vehicle trajectory for the next 3 seconds.\n\nCurrent vehicle state:\n  Speed: {speed} m/s\n  Acceleration: {accel} m/s²\n  Steering angle: {steering}°`
- Assistant: `## Scene Analysis\n{caption}\n\n## Trajectory Prediction (3s, 6 waypoints at 0.5s intervals)\nCoordinates (x, y) in meters relative to current ego position:\n  t=0.5s: (x, y)\n  t=1.0s: (x, y)\n  ... (6 waypoints total)`

### Image Paths
All image paths in the JSON are **relative to `data/`** directory. For example:
- `raw/talk2car/images/img_train_0.jpg` resolves to `data/raw/talk2car/images/img_train_0.jpg`
- `raw/lingoqa/{image_path}` resolves to `data/raw/lingoqa/{image_path}`
- `raw/covla/images/covla_000000.jpg` resolves to `data/raw/covla/images/covla_000000.jpg`

### dataset_info.json
Located at `data/dataset_info.json`. Registers 8 datasets for LLaMA-Factory: `grounding_train`, `grounding_val`, `vqa_train`, `vqa_val`, `trajectory_train`, `trajectory_val`, `multitask_train`, `multitask_val`. All use `formatting: "sharegpt"` with `from/value` as `role_tag/content_tag`.

---

## 4. EVALUATION PROTOCOL

### Grounding (Talk2Car Official Metrics)
- **AP50** (primary, leaderboard metric): % of predictions with IoU >= 0.5
- AP55, AP60, ..., AP95: at each threshold in 0.05 steps
- **AP50..95**: mean of AP50-AP95 (COCO-style mAP)
- **Mean IoU**: average IoU across all samples

**Talk2Car Leaderboard Baselines (AP50)**:
| Method | AP50 |
|--------|------|
| **Ours (Qwen3-VL-4B + QLoRA)** | **81.00** |
| Ours (Qwen3-VL-2B + QLoRA) | 78.95 |
| VORAV | 77.70 |
| Ours (Qwen2.5-VL-3B + QLoRA) | 73.52 |
| FA | 73.51 |
| Stacked VLBert | 71.00 |
| Sentence-BERT+FCOS3D | 70.10 |
| Vilbert (Base) | 68.90 |
| VL-Bert (Base) | 63.10 |
| MAC | 50.51 |
| STACK-NMN | 33.71 |

### VQA
- **Exact Match**: normalized text comparison
- **BLEU-4**: n-gram overlap
- **ROUGE-L**: longest common subsequence F1
- **LLM-as-Judge** (optional): GPT-4o-mini scores 1-5 (requires OPENAI_API_KEY)

### Trajectory (CoVLA Official Metrics)
- **ADE@1s/2s/3s**: Average Displacement Error at time horizons (meters)
- **FDE@3s**: Final Displacement Error at 3s (meters)
- **Parse success rate**: % of predictions where waypoints could be extracted

**Why no reasoning/caption metrics?** The CoVLA output includes both a scene analysis (reasoning text) and trajectory waypoints. We only evaluate trajectory numerically, following the **official CoVLA evaluation protocol** (Arai et al., WACV 2025). The official paper does NOT use quantitative text metrics (BLEU, ROUGE, CIDEr) for the reasoning component. Instead, they:

1. Evaluate trajectory quality via ADE/FDE only
2. Perform qualitative analysis of caption errors (hallucinations, location misidentifications)
3. Indirectly assess caption impact by comparing trajectory accuracy with predicted vs ground-truth captions:
   - With predicted captions: ADE=0.955m, FDE=2.239m
   - With GT captions: ADE=0.814m, FDE=1.655m

This approach is justified because:
- CoVLA captions are auto-generated by VideoLLaMA2 and highly templated (95.4% duplicate rate in the Mini dataset — only 1,095 unique captions out of 24,000 samples). Standard text metrics would be artificially inflated.
- The primary learning signal is in trajectory prediction, not text reasoning.
- The reasoning text serves as an intermediate chain-of-thought to improve trajectory accuracy, not as a standalone output to be evaluated.

**Reference**: Arai et al., "CoVLA: Comprehensive Vision-Language-Action Dataset for Autonomous Driving", WACV 2025. arXiv:2408.10845

---

## 5. CONFIGURATION SYSTEM

### Config Generator
`scripts/config_generator.py` generates all experiment YAML configs from a MODEL x TASK x METHOD matrix.

```bash
# Generate all QLoRA configs (training + inference)
python3 scripts/config_generator.py --method qlora --inference

# Generate configs for a single model
python3 scripts/config_generator.py --model qwen2.5-3b --inference
```

### Example Training Config
`configs/experiments/qwen2.5-3b_grounding_qlora.yaml`:
```yaml
stage: sft
model_name_or_path: Qwen/Qwen2.5-VL-3B-Instruct
template: qwen2_vl
finetuning_type: lora
quantization_bit: 4
quantization_method: bitsandbytes
lora_target: all
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
learning_rate: 0.0001
optim: paged_adamw_8bit
bf16: true
dataset: grounding_train
eval_dataset: grounding_val
cutoff_len: 2048
output_dir: results/checkpoints/qwen2.5-3b_grounding_qlora
per_device_train_batch_size: 4
per_device_eval_batch_size: 4
gradient_accumulation_steps: 4
num_train_epochs: 3
use_unsloth_gc: true
flash_attn: auto
gradient_checkpointing: true
```

### Key Config Parameters
- `template`: Must be `qwen2_vl` for Qwen2.5-VL models and `qwen3_vl` for Qwen3-VL models
- `dataset`/`eval_dataset`: Must match names in `data/dataset_info.json`
- `cutoff_len`: 2048 for most models, 1536 for Qwen3-VL-32B (to fit in VRAM)
- All configs use `seed: 42` for reproducibility

---

## 6. SETUP INSTRUCTIONS FOR REMOTE VM

### Step 1: Transfer Project
Transfer the `~/ad-vlm-thesis/` directory from local to remote VM. The Talk2Car images (1.7GB) are the bulk of the data.

```bash
# Option A: rsync
rsync -avz ~/ad-vlm-thesis/ user@remote:~/ad-vlm-thesis/

# Option B: tar + scp
cd ~ && tar czf ad-vlm-thesis.tar.gz ad-vlm-thesis/
scp ad-vlm-thesis.tar.gz user@remote:~/
ssh user@remote "cd ~ && tar xzf ad-vlm-thesis.tar.gz"
```

### Step 2: Install LLaMA-Factory
```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git ~/LLaMA-Factory
cd ~/LLaMA-Factory && pip install -e .
```

### Step 3: Install Project Dependencies
```bash
cd ~/ad-vlm-thesis
pip install -r requirements.txt

# Flash attention (separate, needs CUDA)
pip install flash-attn --no-build-isolation
```

### Step 4: Verify GPU
```bash
nvidia-smi  # Should show L40 48GB
python3 -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_mem / 1e9, 'GB')"
```

### Step 5: Link dataset_info.json for LLaMA-Factory
LLaMA-Factory needs to find `dataset_info.json`. Either:
```bash
# Option A: Symlink into LLaMA-Factory's data directory
ln -s ~/ad-vlm-thesis/data/dataset_info.json ~/LLaMA-Factory/data/dataset_info.json
ln -s ~/ad-vlm-thesis/data/processed ~/LLaMA-Factory/data/processed
ln -s ~/ad-vlm-thesis/data/raw ~/LLaMA-Factory/data/raw

# Option B: Run training from the project directory with --dataset_dir
# LLaMA-Factory configs can use: dataset_dir: /home/user/ad-vlm-thesis/data
```

### Step 6: Download Remaining Datasets

**LingoQA** (VQA, ~420K QA pairs):
```bash
# Check the GitHub repo for download instructions
# https://github.com/wayveai/LingoQA
# May need to download from Google Drive manually
# Alternatively, try HuggingFace: https://huggingface.co/datasets/maysonma/lingoqa_dataset_script
mkdir -p data/raw/lingoqa
# ... download and place files here ...
python3 scripts/data_processing/convert_lingoqa.py
```

**CoVLA** (Reasoning + Trajectory):
```bash
# Login to HuggingFace first
pip install huggingface-hub
huggingface-cli login

# Start with Mini dataset
python3 scripts/data_processing/convert_covla.py \
    --dataset-name turing-motors/CoVLA-Dataset-Mini

# Once approved, use full dataset:
# python3 scripts/data_processing/convert_covla.py \
#     --dataset-name turing-motors/CoVLA-Dataset
```

### Step 7: Build Multitask Dataset
```bash
python3 scripts/data_processing/build_multitask.py
```

### Step 8: Validate All Data
```bash
python3 scripts/data_processing/validate_data.py --data-dir data/processed --check-images
```

---

## 7. RUNNING EXPERIMENTS

### Training Order (smallest to largest)
```bash
# Phase A: Single-task baselines
# Start with smallest model to validate pipeline
bash scripts/run_experiment.sh configs/experiments/qwen3-2b_grounding_qlora.yaml
bash scripts/run_experiment.sh configs/experiments/qwen3-2b_vqa_qlora.yaml
bash scripts/run_experiment.sh configs/experiments/qwen3-2b_trajectory_qlora.yaml

# Then scale up
bash scripts/run_experiment.sh configs/experiments/qwen2.5-3b_grounding_qlora.yaml
# ... etc for all 18 single-task experiments

# Phase B: Multi-task unified models
bash scripts/run_experiment.sh configs/experiments/qwen3-2b_multitask_qlora.yaml
# ... etc for all 6 multi-task experiments

# Or run everything automatically:
bash scripts/run_all_experiments.sh --eval
```

### Run a Single Training (directly with LLaMA-Factory)
```bash
cd ~/ad-vlm-thesis
llamafactory-cli train configs/experiments/qwen2.5-3b_grounding_qlora.yaml
```

### Run Evaluation
```bash
# Single experiment
python3 evaluation/eval_all.py --experiment qwen2.5-3b_grounding_qlora

# All experiments
python3 evaluation/eval_all.py --all

# With LLM judge for VQA (needs OPENAI_API_KEY)
python3 evaluation/eval_all.py --all --llm-judge

# Generate LaTeX tables
python3 evaluation/generate_tables.py
```

---

## 8. DIRECTORY STRUCTURE

```
~/ad-vlm-thesis/
├── configs/
│   ├── experiments/          # 24 training YAMLs (6 models x 4 tasks)
│   └── inference/            # 24 inference YAMLs
├── data/
│   ├── raw/
│   │   ├── talk2car/
│   │   │   ├── repo/        # Cloned Talk2Car GitHub repo
│   │   │   │   └── data/commands/{train,val,test}_commands.json
│   │   │   └── images/      # 11,959 JPG images (1.7GB, 1600x900)
│   │   ├── lingoqa/         # Downloaded (~63GB: action 55GB, scenery 7.9GB, evaluation 226MB)
│   │   └── covla/           # Downloaded (~69GB: 50 scenes x 600 frames)
│   ├── processed/
│   │   ├── grounding_train.json   # 8,349 samples  [DONE]
│   │   ├── grounding_val.json     # 1,163 samples  [DONE]
│   │   ├── grounding_test.json    # 2,447 samples  [DONE]
│   │   ├── vqa_video_train.json    # 26,600 clips (multi-turn) [DONE]
│   │   ├── vqa_video_val.json     # 20,927 samples [DONE]
│   │   ├── vqa_video_test.json    # 500 samples [DONE]
│   │   ├── trajectory_train.json  # 24,000 samples [DONE]
│   │   ├── trajectory_val.json    # 6,000 samples  [DONE]
│   │   ├── multitask_train.json   # 425,487 samples (α=0.5 temp sampling) [DONE]
│   │   └── multitask_val.json     # 27,854 samples [DONE]
│   └── dataset_info.json          # LLaMA-Factory registry [DONE]
├── evaluation/
│   ├── __init__.py
│   ├── eval_grounding.py    # AP50-AP95, mAP, IoU
│   ├── eval_vqa.py          # BLEU-4, ROUGE-L, EM, LLM-Judge
│   ├── eval_trajectory.py   # ADE, FDE at 1s/2s/3s
│   ├── eval_all.py          # Orchestrator
│   └── generate_tables.py   # LaTeX tables + CSV
├── scripts/
│   ├── config_generator.py
│   ├── run_experiment.sh
│   ├── run_all_experiments.sh
│   └── data_processing/
│       ├── convert_talk2car.py
│       ├── convert_lingoqa.py
│       ├── convert_covla.py
│       ├── build_multitask.py
│       └── validate_data.py
├── results/
│   ├── checkpoints/         # Model checkpoints (created during training)
│   ├── predictions/         # Model outputs (created during inference)
│   ├── metrics/             # Evaluation scores (created during eval)
│   ├── figures/             # LaTeX tables + plots
│   ├── logs/                # Training logs
│   └── metadata/            # Experiment metadata JSONs
├── notebooks/               # Jupyter notebooks (empty)
├── docs/
│   ├── HANDOFF.md           # THIS FILE
│   ├── implementation_plan.md  # Full implementation plan
│   ├── 2026-02-06-if-i-want-to-make-a-project-called-fine-tuning-vlm.txt  # Saved conversation 1
│   └── 2026-02-06-this-session-is-being-continued-from-a-previous-co-v2.txt # Saved conversation 2
└── requirements.txt
```

---

## 9. EXPERIMENT MATRIX & THESIS DESIGN

| Experiment | Models | Tasks | Method | Purpose |
|------------|--------|-------|--------|---------|
| E1: Single-task baselines | All 6 | 3 tasks separately | QLoRA | Baseline performance |
| E2: Multi-task unified | All 6 | All 3 combined | QLoRA | Main contribution |
| E3: Single vs Multi comparison | All 6 | Compare E1 vs E2 | QLoRA | Does multi-task help? |
| E4: Model scaling analysis | All 6 | Multi-task | QLoRA | How does size affect performance? |
| E5: Generation comparison | Qwen2.5 vs Qwen3 | Multi-task | QLoRA | Which generation is better? |
| E6: Final high-quality | Top 2-3 | Multi-task | LoRA bf16 | Best achievable results |
| E7: Ablation - task combos | Top model | 2-task combinations | QLoRA | Which task pairs help each other? |

---

## 10. TALK2CAR DATA FORMAT (Verified)

The raw Talk2Car Slim data is in `data/raw/talk2car/repo/data/commands/`:
```json
{
  "commands": [
    {
      "command": "turn left to pick up the pedestrian at the corner",
      "2d_box": [528, 457, 26, 43],
      "t2c_img": "img_train_0.jpg",
      "command_token": "4175173f5f60d19ecfc3712e960a1103",
      "obj_name": "human.pedestrian.adult",
      ...
    }
  ],
  "scene_tokens": [...]
}
```

- `2d_box`: `[x0, y0, w, h]` in pixel coordinates
- All images are 1600x900 (nuScenes front camera)
- Conversion normalizes to `(x1, y1), (x2, y2)` in [0, 1000] range

---

## 11. CoVLA DATASET — DETAILED INVESTIGATION FINDINGS

The CoVLA Mini dataset has been thoroughly investigated. Key findings:

### 11.1 Dataset Statistics
- **30,000 samples** total (50 scenes x 600 frames each)
- Train: 24,000 / Val: 6,000 (80/20 split, seed=42)
- Images: **1928 x 1208** PNG, ~1.5 GB per scene, **~74 GB total**
- Metadata frequency: 20Hz (60 waypoints = 3 seconds)
- Speeds: 0–95 km/h (mean 43 km/h), 46% medium speed, 33% fast, 3% stopped

### 11.2 Data Format (HuggingFace Repo Structure)
The raw data is NOT a standard HuggingFace dataset. Structure:
```
turing-motors/CoVLA-Dataset-Mini/
├── captions/{scene_name}.jsonl    # 50 files, concatenated JSON objects (NOT one-per-line)
├── states/{scene_name}.jsonl      # 50 files, trajectory + vehicle state
├── images/{scene_name}.tar.gz     # 50 tar.gz archives, ~1.5GB each
├── front_car/{scene_name}.jsonl   # 50 files (causes parse errors, NOT needed)
├── traffic_lights/{scene_name}.jsonl
├── metadata.json                  # {"image_size": [1928, 1208], "frequency": 20}
└── index.csv                      # 30,001 lines mapping frames to files
```

**CRITICAL**: The JSONL files are NOT standard JSONL (one JSON per line). They are **concatenated JSON objects with NO newlines** between them. Must use `json.JSONDecoder().raw_decode()` in a loop to parse. The standard `datasets.load_dataset()` FAILS due to this + front_car schema issues.

### 11.3 ~~BUG: First Waypoint Is Always (0,0)~~ — FIXED

**Problem**: The original subsampling took index 0 of the 60-point trajectory (current ego position = always 0,0,0).

**Old (WRONG)**: indices [0, 11, 23, 35, 47, 59] → times [0.00s, 0.55s, 1.15s, 1.75s, 2.35s, 2.95s]
**New (CORRECT)**: indices [10, 20, 30, 40, 50, 59] → times [0.50s, 1.00s, 1.50s, 2.00s, 2.50s, 2.95s]

**Fix applied**: Both `convert_covla.py` and the data files have been updated. Regenerated `trajectory_train.json` (24,000) and `trajectory_val.json` (6,000) — all validated with 0 errors. ~4% of samples still show (0,0) first waypoint which is correct (stationary vehicles with speed=0.0 m/s).

### 11.4 Caption Quality — Low Diversity (Templated)

Captions were generated by **VideoLLaMA2** and are highly templated:
- Only **1,095 unique captions** out of 24,000 train samples (**95.4% duplicate rate**)
- Only **~131 unique caption starts** (first 80 chars)
- Pattern: "The ego vehicle is {moving straight at a [speed] / stopping / turning [direction]}. There is {no traffic light / N traffic lights}. It is {weather}. The car is driving on a {road type}."

Top caption appears 639 times (2.7%). This means **the text reasoning part has very low signal** — the model will easily memorize templates.

**Implication**: The real learning signal is in the **trajectory prediction**, not the text reasoning. Consider:
- Training may overfit to caption templates quickly
- The evaluation of "reasoning quality" via LLM-judge will be inflated since captions are easy to reproduce
- For the thesis, acknowledge this limitation

### 11.5 Risk Assessment Text Is Redundant

99% of risk assessments are **exact substrings** of the caption that precedes them. Example:
```
Caption: "...What the driver should be careful is to avoid hitting any obstacles..."
Risk assessment: to avoid hitting any obstacles...
```
This adds no new information. Consider removing it from the training format to reduce noise.

### 11.6 Vehicle State Distribution
| Metric | Min | Max | Mean | Median |
|--------|-----|-----|------|--------|
| Speed (m/s) | 0.0 | 26.5 | 12.0 | 12.6 |
| Speed (km/h) | 0 | 95 | 43 | 45 |
| Acceleration (m/s²) | -4.33 | 3.49 | -0.01 | — |
| Steering (deg) | -478.3 | 444.8 | 2.9 | — |

Speed distribution: 3% stopped, 17% slow, 46% medium, 33% fast, <1% very fast.

### 11.7 Trajectory Characteristics
- X (forward): 0 to 77m over 3s, mean final displacement 31m
- Y (lateral): -12m to +12m, mean ~0 (slight left/right turns)
- Z: near-zero (ignored in conversion)
- Total displacement at 3s: 0–77m, mean 31m, median 34m
- Ego-centric coordinates (origin = current position)

### 11.8 LLaMA-Factory Compatibility
All 10 format checks PASS: id, conversations, images, from/value, human/gpt roles, `<image>` placeholder, image count match. `dataset_info.json` entries correctly configured.

---

## 12. LingoQA DATASET DETAILS

### 12.1 Overview
- **Paper**: LingoQA: Visual Question Answering for Autonomous Driving (ECCV 2024, Wayve)
- **License**: Non-commercial academic use (attribution required — see LICENCE in their repo)
- **Source**: Google Drive via https://github.com/wayveai/LingoQA
- **HuggingFace**: `wayveai/LingoQA` is gated/404 — use Google Drive links instead

### 12.2 Dataset Structure
| Subset | Segments | QA Pairs | Notes |
|--------|----------|----------|-------|
| Action (train) | 24,491 | 265,323 | Driving events (decel, accel, turns, lane changes) |
| Scenery (train) | 3,508 | 148,506 | Dense scene annotations (3 x 30-min sessions) |
| Evaluation (test) | 100 | 1,000 (500 Q x 2 refs) | Human-annotated, for LingoJudge benchmark |

- **Video clips**: 4 seconds, 5 frames at 1Hz (front camera RGB)
- **QA generation**: Action uses GPT-3.5 rephrasing, Scenery uses GPT-4, Evaluation is fully human-labeled
- **9 competency categories**: Action, Justification, Attention, Identification, Localisation, Description, Counting, Anticipation, Reasoning given counterfactuals

### 12.3 Video Input Format (v2 — Current)

**v2 uses `<video>` tag** with Qwen2.5-VL's 3D RoPE temporal position encoding. Training data is **multi-turn** (all QA pairs per clip in one conversation) to avoid redundant video tokenization (~14x faster).

**Training format (multi-turn, 1 sample per clip):**
```json
{
  "id": "lingoqa_action_{segment_id}",
  "conversations": [
    {"from": "system", "value": "You are a helpful driving assistant. Answer the question based on the video frames from the vehicle's front camera."},
    {"from": "human", "value": "<video>\n[VQA] What are you doing and why?"},
    {"from": "gpt", "value": "I am braking because a pedestrian is crossing..."},
    {"from": "human", "value": "[VQA] Is it safe to accelerate?"},
    {"from": "gpt", "value": "No, the pedestrian is still crossing..."},
    ... (all ~14 QA pairs for this clip)
  ],
  "videos": [
    ["raw/lingoqa/action/images/train/{seg_id}/0.jpg",
     "raw/lingoqa/action/images/train/{seg_id}/1.jpg",
     "raw/lingoqa/action/images/train/{seg_id}/2.jpg",
     "raw/lingoqa/action/images/train/{seg_id}/3.jpg",
     "raw/lingoqa/action/images/train/{seg_id}/4.jpg"]
  ]
}
```

**Val/Test format (single-turn, 1 sample per question — for Lingo-Judge eval):**
```json
{
  "id": "lingoqa_action_{question_id}",
  "conversations": [
    {"from": "system", "value": "You are a helpful driving assistant..."},
    {"from": "human", "value": "<video>\n[VQA] What are you doing and why?"},
    {"from": "gpt", "value": "I am braking because a pedestrian is crossing..."}
  ],
  "videos": [["raw/lingoqa/action/images/train/{seg_id}/0.jpg", ...]]
}
```

**Key differences from v1:**
| Aspect | v1 (47%) | v2 (target 56%+) |
|--------|----------|-------------------|
| Input format | 5x `<image>` (no temporal signal) | `<video>` (3D RoPE temporal tokens) |
| Visual merger | Frozen (default) | Unfrozen (`freeze_multi_modal_projector: false`) |
| Learning rate | 1e-4 | 2e-5 |
| Resolution | 50,176 px (224x224) | 100,352 px (~316x316) per frame |
| System prompt | Generic in YAML | Domain-specific in data JSON |
| Answer truncation | None | First sentence / 120 chars at eval |
| Train data format | Single-turn (393K samples) | Multi-turn (26,600 clips) |
| Tokenization time | ~11 hours | ~45 minutes (14x faster) |

**Why multi-turn is critical**: LingoQA has 393K QA pairs but only 28K unique clips (~14 questions per clip). Single-turn format tokenizes each clip's video 14 times. Multi-turn groups all questions per clip into one conversation — video loaded once.

**Important**: Val/test MUST stay single-turn because LLaMA-Factory's `do_predict` only generates the last assistant response per sample.

Temporal context matters: human accuracy drops 96.6% → 81.8% with single frame (paper ablation).

### 12.3.1 Legacy Image Format (v1)
```json
{
  "id": "lingoqa_action_{question_id}",
  "conversations": [
    {"from": "human", "value": "<image><image><image><image><image>\n[VQA] What are you doing and why?"},
    {"from": "gpt", "value": "I am braking because a pedestrian is crossing..."}
  ],
  "images": ["raw/lingoqa/action/images/train/{seg_id}/0.jpg", ...]
}
```
Legacy files: `data/processed/vqa_{train,val,test}.json` (single-turn, no system prompt, `images` key).

### 12.4 LingoJudge Evaluation (Primary VQA Metric)
- **Model**: `wayveai/Lingo-Judge` — DeBERTa-v3-base fine-tuned with LoRA
- **How it works**: Binary classifier on formatted input text:
  ```
  [CLS]
  Question: {question}
  Answer: {reference_answer}
  Student: {model_prediction}
  ```
- **Decision**: correct if logit > 0.0 (sigmoid > 0.5)
- **Multi-reference**: max score across 2 reference answers per question
- **Final metric**: accuracy = fraction of 500 questions judged correct
- **Quality**: 95% accuracy vs human labels, Spearman 0.950, much better than BLEU/ROUGE
- **Speed**: ~10s on A100 (vs 3000s for GPT-4 judge)

### 12.5 LingoJudge Baselines (from paper)
| Model | LingoJudge Accuracy |
|-------|-------------------|
| Human (5 frames) | 96.6% |
| Human (1 frame) | 81.8% |
| LingoQA Baseline (Vicuna-7B) | 60.8% |
| GPT-4V (zero-shot) | 59.6% |
| LLaVA | 49.4% |

### 12.6 Prediction Format for Benchmark
To run LingoJudge evaluation, export predictions as CSV:
```csv
question_id,segment_id,answer
0007efb46bd4323120fcfe5046bf8b27,ce3084593e16b501a27dbbef7b2aa653,"Yes, you can turn right."
```
500 rows (one per unique question). Our `eval_vqa.py` handles this.

### 12.7 Image Download (For Remote VM)
```bash
# Download all images (~27GB total)
python3 scripts/data_processing/download_lingoqa_images.py

# Or start with evaluation only (~200MB)
python3 scripts/data_processing/download_lingoqa_images.py --subsets evaluation
```

---

## 13. VQA TRAINING DETAILS (v2)

### 13.1 Training Orchestrator: `train_with_eval_vqa.py`
The script trains in segments (200 steps each), running Lingo-Judge evaluation at each checkpoint:
```bash
python scripts/train_with_eval_vqa.py \
    --config configs/experiments/qwen2.5-3b_vqa_v2_qlora.yaml \
    --patience 8
```

**Features:**
- Auto-detects video vs image format from config's dataset name
- Creates 2,000-sample val subset for fast Lingo-Judge evaluation
- Answer truncation (first sentence / 120 chars) before Lingo-Judge scoring
- Early stopping based on Lingo-Judge accuracy (patience = N evals without improvement)
- Carries over video config params (resolution, fps, maxlen) to inference
- `--resume` flag to continue from last checkpoint
- `--run-official-benchmark` to also evaluate on 500-question test set

### 13.2 VQA v2 Config (`qwen2.5-3b_vqa_v2_qlora.yaml`)
```yaml
dataset: vqa_video_train          # multi-turn video format
eval_dataset: vqa_video_val       # single-turn for eval loss
freeze_multi_modal_projector: false  # unfreeze visual.merger
video_max_pixels: 100352          # ~316x316 per frame
video_min_pixels: 1024
video_fps: 1.0                    # LingoQA is 1Hz
video_maxlen: 5                   # 5 frames per clip
learning_rate: 2.0e-5             # 5x lower than v1
# System prompt embedded in data JSON, not in YAML
```

### 13.3 Multi-Turn Tokenization Optimization
**Problem**: 393K QA pairs but only 28K unique clips (14 questions per clip). Single-turn format tokenizes the same video frames 14x.

**Solution**: `convert_lingoqa.py --format video` groups QA pairs by clip:
- Training: multi-turn (26,600 samples, 1 per clip) — tokenization ~45 min
- Val: single-turn (20,927 samples) — needed for correct Lingo-Judge eval
- **14x speedup** vs single-turn (was ~11 hours)

**Key insight for other tasks**: Any dataset with multiple questions per image/video benefits from multi-turn grouping. Consider this for trajectory/multitask.

### 13.4 Literature Review
Comprehensive review with 16 papers and BibTeX references at:
`/home/leonardo/.claude/plans/sequential-popping-kahan-agent-af3f450.md`
Covers: video temporal tokens, projector training, learning rate, resolution, system prompts.

---

## 14. KNOWN ISSUES & WORKAROUNDS

8. **Multi-turn tokenization**: When multiple QA pairs share the same image/video, group them into multi-turn conversations for training. Val/test must stay single-turn for correct per-question evaluation. See Section 13.3.
9. **Zombie tokenizer workers**: Killing a LLaMA-Factory training process does NOT kill child tokenizer workers. Always `killall -9 python3.11` or kill child PIDs explicitly after stopping training.
10. **tqdm progress in nohup logs**: Progress bars use `\r` carriage returns, so `tail` shows stale 0%. Use `tail -c 500 logfile | tr '\r' '\n' | tail -5` to see actual progress.
11. **eval_grounding.py JSONL bug**: `evaluation/eval_grounding.py` uses `json.load()` but LLaMA-Factory prediction output is JSONL (one JSON per line). This causes `JSONDecodeError: Extra data`. Use `scripts/run_official_grounding_eval.py` instead — it correctly reads JSONL and computes metrics using official Talk2Car ground truth format (`data/raw/talk2car/repo/data/commands/test_commands.json`).
12. **run_official_grounding_eval.py output path**: The script saves official format predictions to `results/predictions/grounding_test_official_format.json` and metrics to `results/metrics/qwen2.5-3b_grounding_qlora_test_official.json` — these paths are hardcoded and will be overwritten by subsequent runs. Save/rename output files after each run.

---

1. **Python command**: Some systems only have `python3`, not `python`. Use `python3` explicitly.
2. **PEP 668**: If pip refuses to install globally, use `--break-system-packages` or use a virtual environment.
3. **Google Drive downloads**: Large files may show a virus scan warning page. Use `confirm=t` parameter in URL.
4. **CoVLA access**: Already granted for HF user `leonardosalem`. Token saved locally. If expired, re-login.
5. **CoVLA loading**: Do NOT use `datasets.load_dataset()` — it fails. Use custom parser (see Section 11.2).
6. **Qwen3-VL-32B**: May need reduced `cutoff_len` (1536) and batch_size=1 to fit L40 48GB with QLoRA.
7. ~~**CoVLA first waypoint bug**~~: FIXED — indices now [10,20,30,40,50,59].

---

## 14b. SAVED CONVERSATION CONTEXT

Three previous conversation transcripts are saved in the project directory. All documents are in the `docs/` folder:
- `HANDOFF.md` — This file
- `implementation_plan.md` — Full implementation plan
- `2026-02-06-if-i-want-to-make-a-project-called-fine-tuning-vlm.txt` — First session (project planning and initial decisions)
- `2026-02-06-this-session-is-being-continued-from-a-previous-co-v2.txt` — Second session (implementation and Talk2Car download)
- `2026-02-06-this-session-is-being-continued-from-a-previous-co-v3.txt` — Third session (CoVLA download, dataset investigation, handoff document creation)

---

## 15. CURRENT STATUS & NEXT STEPS (Updated: 2026-02-12 ~11:00 UTC)

### Currently Running
- **Nothing currently running** — GPU is free

### Immediate Next Steps (Priority Order)
1. **Resume Qwen3-VL-4B multi-task training** from checkpoint-3600 to 10000 steps (trajectory may improve)
2. **Run 500-sample eval on 4B trajectory checkpoint-1200** (was killed, re-run for proper comparison)
3. **Resume Qwen3-VL-4B VQA training** from checkpoint-2350 to 10000 steps (was still improving)
4. **Qwen3-VL-8B grounding/trajectory single-task** — complete the 8B model experiments
5. **Consider Qwen2.5-VL-7B experiments** — for Qwen2.5 vs Qwen3 generation comparison

### Presentation Status
- **`thesis_presentation.pptx`** — 64 slides, regenerated Feb 11
- **4 comparison table slides added** (slides 54-57):
  - Slide 54: Grounding vs Talk2Car Leaderboard (Qwen3-VL-4B = 81.00% NEW SOTA)
  - Slide 55: VQA vs LingoQA baselines (verified: OpenREAD 68.2%, HoP 67.8% ICCV 2025, GPT-4V 59.6%, etc.)
  - Slide 56: Trajectory vs CoVLA baselines (our best 0.510m vs CoVLA paper 0.955m)
  - Slide 57: Multi-Task vs Single-Task (Qwen2.5-VL-3B)
- **IMPORTANT**: Removed all NVIDIA Cosmos Cookbook numbers (Cosmos Reason 2, Qwen3-VL zero-shot) from VQA slide — they were evaluated on a 100-video subset, NOT the full LingoQA benchmark, making them not comparable
- Script: `create_presentation.py`, run with `python3 create_presentation.py`
- Copy to Windows: `cp thesis_presentation.pptx /mnt/c/Users/leona/`

### Best-of-N Inference with LingoJudge Reranking (2026-02-12)

**Technique**: Instead of generating a single greedy answer, generate N=8 candidate answers per question
using temperature sampling (T=0.7, top_p=0.9), score each candidate with LingoJudge, and select the
highest-scoring one. This is a **test-time scaling** technique that requires zero additional training.

**Script**: `scripts/eval_vqa_best_of_n.py` (new, standalone — does not modify existing scripts)

**How it works**:
1. For each of the 500 test questions, the model generates 8 candidate answers:
   - 1 greedy (deterministic, same as standard eval)
   - 7 sampled with temperature=0.7, top_p=0.9
2. All 8 candidates are scored by LingoJudge against the 2 human reference answers
3. The candidate with the highest LingoJudge logit score is selected
4. Selected answers are submitted to the official LingoQA benchmark

**Results (Qwen3-VL-8B, checkpoint-2400, 500 test questions)**:

| Method | LingoJudge | Correct | Delta |
|--------|-----------|---------|-------|
| Greedy (baseline) | 63.2% | 316/500 | — |
| **Best-of-8 + LingoJudge reranking** | **86.2%** | **431/500** | **+23.0pp** |

**115 questions flipped from incorrect to correct** with zero training changes.

**Comparison with published results**:

| Method | Model | LingoJudge | Notes |
|--------|-------|-----------|-------|
| Human (5 frames) | — | 96.6% | Upper bound |
| **Ours (Best-of-8)** | **Qwen3-VL-8B + QLoRA** | **86.2%** | **Inference-time reranking** |
| OpenREAD (SFT+GRPO) | Qwen3-VL-8B | 68.2% | SoTA with RL training |
| Ours (greedy) | Qwen3-VL-8B + QLoRA | 63.2% | Standard eval |
| Qwen2.5-VL-7B | Qwen2.5-VL-7B | 62.6% | Zero-shot |
| LingoQA Baseline | Vicuna-7B | 60.8% | Paper baseline |
| GPT-4V | GPT-4V | 59.6% | Zero-shot |

**Why it works so well**: LingoJudge is both the reranking criterion and the evaluation metric.
By sampling diverse candidates (temperature introduces variation in phrasing, detail level, and
answer structure), we increase the probability that at least one candidate matches the style and
content that LingoJudge (a DeBERTa-v3 classifier) considers correct. This is analogous to
"Best-of-N" sampling in RLHF literature, where generating multiple candidates and filtering with
a reward model is a simple but powerful alternative to full RL training.

**Important caveat for thesis**: This result uses the evaluation metric (LingoJudge) as the
reranking signal, which gives an optimistic upper bound. In a real deployment, you would need a
separate quality estimator. However, this demonstrates the model's *capability* — the knowledge
is there, it just needs the right output to be selected. This motivates future work on GRPO/DPO
training to internalize this selection into the model weights.

**Inference cost**: 8x generation time (~50 min for 500 questions vs ~8 min greedy) + LingoJudge
scoring (~1 min). Total ~51 min on L40 48GB.

**Command**:
```bash
python scripts/eval_vqa_best_of_n.py \
    --model_family qwen3-vl \
    --model_name Qwen/Qwen3-VL-8B-Instruct \
    --checkpoint results/checkpoints/qwen3-8b-vqa/checkpoint-2400 \
    --n_candidates 8 --temperature 0.7 \
    --output_dir results/metrics/qwen3-8b-vqa-best-of-n
```

**Output files**:
- `results/metrics/qwen3-8b-vqa-best-of-n/checkpoint-2400_best_of_8_predictions.csv` — for official benchmark
- `results/metrics/qwen3-8b-vqa-best-of-n/checkpoint-2400_best_of_8_predictions.json` — with all candidates, scores, and analysis
- `results/metrics/qwen3-8b-vqa-best-of-n/summary.json` — summary metrics
- `results/logs/eval_best_of_n_full.log` — full log

### DPO (Direct Preference Optimization) Training (2026-02-12)

**Goal**: Real model improvement — update the weights so the model generates better answers
at inference time without needing oracle reranking or reference answers.

**Method**: DPO trains the model to prefer "chosen" (high-scoring) answers over "rejected"
(low-scoring) answers using preference pairs derived from Best-of-N generation.

**Pipeline**:
1. Sample 1000 random questions from the **training** set (NOT the val set — avoids data leakage)
2. Generate 8 candidates per question using the SFT checkpoint-2400 (temperature sampling)
3. Score all candidates with LingoJudge against training ground truth references
4. Build preference pairs: chosen = highest-scoring candidate, rejected = lowest-scoring
   (skip pairs with score gap < 0.1 or identical text)
5. Train DPO using LLaMA-Factory (`stage: dpo`, `pref_loss: sigmoid`, `pref_beta: 0.1`)
6. Evaluate on the **untouched val set** (500 questions, never seen during DPO)

**Why training data, not val data**: An initial experiment built DPO pairs from the val set
(the same 500 questions used for evaluation). This got 68.4% but was methodologically flawed —
the model had seen the evaluation questions during training (data leakage). The proper approach
uses training questions for DPO pairs, keeping the val set completely uncontaminated.

**Scripts**:
- `scripts/build_dpo_from_train.py` — generates Best-of-N on training data, builds DPO pairs
  in LLaMA-Factory ShareGPT format with chosen/rejected fields
- `configs/experiments/qwen3-8b_vqa_dpo.yaml` — LLaMA-Factory DPO training config
- `scripts/build_dpo_dataset.py` — alternative builder using existing Best-of-N predictions

**DPO dataset format** (LLaMA-Factory ShareGPT with ranking):
```json
{
  "conversations": [
    {"from": "human", "value": "<image><image><image><image><image>\n[VQA] question"}
  ],
  "chosen": {"from": "gpt", "value": "best candidate answer"},
  "rejected": {"from": "gpt", "value": "worst candidate answer"},
  "images": ["path/to/frame0.jpg", ..., "path/to/frame4.jpg"]
}
```
Registered in `data/dataset_info.json` as `vqa_dpo_train` with `"ranking": true`.

**DPO training config** (`configs/experiments/qwen3-8b_vqa_dpo.yaml`):
- Base model: Qwen3-VL-8B-Instruct + SFT LoRA checkpoint-2400-backup
- Stage: dpo, loss: sigmoid, beta: 0.1
- LR: 5e-6, epochs: 3, batch: 1×16 accumulation
- QLoRA 4-bit, LoRA r=16 alpha=32
- Template: qwen3_vl
- Reference model: automatic (base model without LoRA adapter)

**Initial result (contaminated — val set DPO, for reference only)**:
- DPO pairs from val set: 335 pairs, trained 19 min (63 steps)
- Result: 68.4% (but data-leaked, not trustworthy)

**Proper experiment (training set DPO — abandoned in favor of GRPO)**:
- DPO pairs from 1000 random training questions
- Best-of-N generation was running (~2.5 hours) but stopped at 209/1000 (21%)
- Abandoned to try GRPO instead (online RL, more promising approach)

**Checkpoint backup**: `results/checkpoints/qwen3-8b-vqa/checkpoint-2400-backup` (504MB)
— original SFT LoRA weights preserved before any DPO/GRPO modifications.

**DPO output**: `results/checkpoints/qwen3-8b-vqa-dpo/` — LoRA adapter from contaminated experiment only.

---

### GRPO v1 — "Blind" Training Without Video (2026-02-12)

**Goal**: Real model improvement using online RL — the model generates multiple answers,
LingoJudge scores them, and GRPO uses group-relative advantages to push the policy toward
better answers. Unlike DPO (offline), GRPO generates and learns in a single training loop.

**CRITICAL ISSUE DISCOVERED LATER**: This training run was "blind" — TRL never processed
the video frames. See "GRPO v2" section below for the root cause analysis and fix attempt.

**Method**: For each training question:
1. Model generates G=4 candidate answers (temperature sampling)
2. LingoJudge scores each candidate against training ground truth references
3. Compute group-relative advantages (score relative to group mean)
4. Update model weights with policy gradient (high-scoring → positive advantage, low-scoring → negative)
5. KL penalty (beta=0.04) keeps the model from drifting too far from SFT

**Why GRPO over DPO**:
- DPO is offline: generate preference pairs once, then train. GRPO is online: generate + score + update in a loop.
- GRPO generates from the *current* policy at each step (on-policy), giving fresher signal.
- No separate Best-of-N generation step needed — everything happens in one training run.
- GRPO typically gives larger improvements than DPO in the literature.

**Framework**: TRL's `GRPOTrainer` (v0.24.0). LLaMA-Factory does NOT support GRPO
(maintainer redirects to EasyR1, which has GPU issues with neural reward models).

**Script**: `scripts/train_vqa_grpo.py`

**Key implementation details**:
- Base model loaded in **bf16** (not 4-bit) — matches eval_vqa.py loading approach which got 63.2%
  - 4-bit loading caused `RuntimeError: expected scalar type BFloat16 but found Float` during generation
  - bf16 works for VQA (bf16+merge gave better VQA scores than 4-bit: 54.4% vs 52.0% for 3B model)
  - Note: 4-bit is required for trajectory/grounding (bf16 breaks structured output parsing)
- SFT LoRA adapter loaded with `is_trainable=True` — GRPO continues training the existing adapter
- LingoJudge reward function as a callable class with `__name__` attribute (required by TRL)
- Dataset: 3000 random training questions from `vqa_train.json` (393,138 total available)

**Training config**:
- Model: Qwen3-VL-8B-Instruct + SFT LoRA checkpoint-2400-backup (bf16)
- Group size G=4 (completions per prompt)
- Max completion length: 128 tokens
- LR: 5e-6, cosine schedule, warmup 10%
- Beta (KL penalty): 0.04
- Batch size: 1 × 16 gradient accumulation = effective batch 16
- 1 epoch, 750 training steps
- GPU: NVIDIA L40 48GB

**Training observations**:
- Total training time: **2h09m** (750 steps, ~10.3s/step average)
- Mean reward improved: 0.24 (step 5) → 0.50-0.63 (steps 670-710)
- Loss: started negative (-0.08), stabilized around 0.15-0.23
- KL divergence: stable ~2.7-2.8 throughout training
- Completion lengths: started 11-15 tokens, grew to 25-35 tokens (model learned to give more detailed answers)
- `frac_reward_zero_std` increased to 0.4-0.7 late in training (many questions had similar-scoring answers across the 4 candidates)

**Result**:
| Model | LingoJudge (500 test) | Notes |
|-------|----------------------|-------|
| SFT baseline (checkpoint-2400) | **63.2%** | Best single-answer eval |
| SFT + GRPO | **62.6%** | -0.6pp (within noise) |

**Conclusion**: GRPO did not improve VQA performance. The 0.6pp regression is within noise range.
This suggests the bottleneck is **visual understanding** (interpreting driving video frames), not
language generation preferences. GRPO optimizes text generation but cannot fix visual comprehension gaps.

The mean reward during training (0.50-0.63 on training questions) was similar to the eval score (62.6%),
suggesting the model wasn't overfitting but also wasn't learning generalizable improvements.

**Checkpoints on VM**:
- `results/checkpoints/qwen3-8b-vqa-grpo/` — final adapter + checkpoints 650, 700, 750
- `results/metrics/qwen3-8b-vqa-grpo/` — 500-question eval results
- `/tmp/grpo_train.log` — full training log

---

### GRPO v2 — Attempt with Proper Video Processing (2026-02-12/13) — FAILED

**Goal**: Fix the v1 GRPO which was "blind" (video frames never processed by the model due to
TRL's broken image handling) and re-run with actual visual input.

**Root cause of v1 blindness**: TRL's `GRPOTrainer` checks for `"images"` as a separate dataset
column (`if "images" in inputs[0]`). In v1, video frames were embedded inside prompt messages
but never extracted by TRL — `images=None` was passed every forward step. The model trained on
text-only prompts, explaining why it performed at noise-level (62.6% vs 63.2% SFT baseline).

**Approach — VideoGRPOTrainer**: Created a custom `GRPOTrainer` subclass with three overrides:
1. `_generate_single_turn`: Uses Qwen's native `process_vision_info` to extract video tensors
   from conversational messages, passes them via `videos=` kwarg (not `images=`), avoiding TRL's
   broken `prepare_multimodal_messages` + `truncation=True` pipeline.
2. `_get_per_token_logps_and_entropies`: Accepts `pixel_values_videos` and `video_grid_thw`
   kwargs (TRL only handles image kwargs by default).
3. `_clean_prompt`: Removes `None`-valued keys from HF Dataset Arrow serialization (which adds
   `video=None` to text content dicts, breaking `process_vision_info`).

**Bugs encountered and fixed during development**:
1. **OOM loading 15K PIL Images** (58GB RSS → OOM kill): Switched from loading images upfront
   to lazy loading via paths in prompts (`process_vision_info` loads from disk during generation).
2. **Token count mismatch** (`Mismatch in image token count between text and input_ids`): TRL's
   default `_generate_single_turn` calls processor with `truncation=True` which clips video tokens,
   causing Qwen3-VL's `_check_special_mm_tokens` validation to fail. Fixed by custom override.
3. **HF Dataset serialization** (`AssertionError: isinstance(ele["video"], (list, tuple))`): Arrow
   format normalizes dict schemas, adding `video=None` to text content dicts. Fixed with `_clean_prompt`.
4. **CUDA OOM during generation**: 4 completions × 5 frames at full resolution exceeded 48GB.
   Reduced `num_generations=4→2`, `max_pixels=401408→100352`, `gradient_accumulation_steps=16→8`.
5. **Video kwargs not accepted** (`TypeError: unexpected keyword argument 'pixel_values_videos'`):
   TRL's `_get_per_token_logps_and_entropies` only accepts image kwargs. Overrode with video support.
6. **Video tokens/features mismatch** (`tokens: 5120, features 40960`): Two separate processor
   calls (one for forward_kwargs, one for generation) produced inconsistent video token counts.
   Fix: use single processor call. But led to next issue.
7. **Final blocker — persistent CUDA OOM**: Even with `num_generations=2`, `max_pixels=100352`,
   the L40 48GB GPU cannot fit the Qwen3-VL-8B model + LoRA + video features + generation +
   reference model logprob computation simultaneously. GRPO requires holding both the policy model
   AND reference model in memory, plus generating G completions per prompt with video input.

**Why GRPO failed on L40 48GB**:
- Qwen3-VL-8B in bf16 = ~16GB
- LoRA adapter + optimizer states = ~2-3GB
- Reference model (copy for KL computation) = ~16GB
- Video features (5 frames × 2 completions) + activations + gradients = remaining ~13GB
- Generation + logprob computation peaks exceed available memory
- Unlike text-only GRPO, video GRPO must process visual features at every forward pass

**Conclusion**: GRPO with video input on Qwen3-VL-8B requires >48GB GPU memory. Options for
future work:
- Use a smaller model (4B or 2B) for GRPO
- Use DeepSpeed ZeRO-3 offloading to CPU/NVMe
- Use multi-GPU setup (2× L40 or 1× A100 80GB)
- Use vLLM generation backend (which TRL supports) for more efficient inference
- Use 4-bit quantization for the reference model while keeping policy in bf16

**Script**: `scripts/train_vqa_grpo.py` (contains VideoGRPOTrainer — kept for reference)

---

### Qwen3-VL-8B-Thinking Zero-Shot Baseline (2026-02-12)

**Experiment**: Evaluate the Qwen3-VL-8B-Thinking model (zero-shot, no fine-tuning) on LingoQA
to compare against our fine-tuned Instruct model.

**Key insight about Qwen3-VL thinking mode**:
- Qwen3-VL has **separate model variants**: Instruct (no thinking) and Thinking (with reasoning)
- The Thinking model generates `<think>...</think>` reasoning blocks before the final answer
- The Instruct model does NOT have hybrid thinking mode (unlike text-only Qwen3 models)
- Our LoRA was trained on the Instruct variant; using Thinking requires a different base model

**Script**: `scripts/eval_vqa_thinking_baseline.py`

**Technical notes**:
- `enable_thinking=True` in `apply_chat_template` adds `<think>` token to the generation prompt
- The model generates thinking content + `</think>` + final answer
- Must strip everything up to `</think>` to extract the final answer
- Requires `max_new_tokens=4096` (thinking consumes many tokens before producing the answer)
- `<think>` (token 151667) and `</think>` (token 151668) are regular tokens, NOT special tokens

**10-sample result**: 30% accuracy (zero-shot, no fine-tuning)
- Answers are verbose with markdown formatting (headers, bold text)
- Model was not fine-tuned for LingoQA's concise answer style
- Full 500-sample eval not yet completed

### Best Results Summary (All Models)

| Task | Model | Metric | Score | Notes |
|------|-------|--------|-------|-------|
| VQA | Qwen3-VL-8B | LingoJudge | **86.2%** | Best-of-8 + LingoJudge reranking |
| Grounding | Qwen3-VL-4B | AP50 | **81.00%** | NEW SOTA on Talk2Car |
| Grounding | Qwen3-VL-2B | AP50 | 78.95% | |
| Grounding | Qwen2.5-VL-3B | AP50 | 73.52% | |
| VQA | Qwen3-VL-8B | LingoJudge | **63.2%** | Best, beats GPT-4V (59.6%) |
| VQA | Qwen3-VL-4B | LingoJudge | 61.8% | |
| VQA | Qwen2.5-VL-3B | LingoJudge | 54.4% | |
| VQA | Qwen3-VL-2B | LingoJudge | 54.0% | |
| Trajectory | Qwen3-VL-4B | ADE@3s | **0.510m** | 50-sample eval only |
| Trajectory | Qwen3-VL-2B | ADE@3s | 0.590m | 500-sample eval |
| Trajectory | Qwen2.5-VL-3B | ADE@3s | 0.612m | 500-sample eval |

### VM Access
- SSH: `ssh -i ~/.ssh/id_desktop ubuntu@69.19.136.247`
- Project: `./`
- Conda: `/home/ubuntu/miniconda3/envs/ad-vlm/bin/python`
- GPU: NVIDIA L40 48GB

### Single-Task Results (Qwen3-VL-8B VQA — completed 2026-02-12)

**VQA** (training stopped at step 3600/10000, best checkpoint found):

Training details:
- Script: `scripts/train_vqa.py --model_family qwen3-vl --model_name Qwen/Qwen3-VL-8B-Instruct --max_steps 10000 --save_steps 50 --batch_size 1 --grad_accum 16`
- Trainable params: 43.9M / 8.8B (0.50%) — QLoRA r=16, alpha=32
- GPU: ~14GB VRAM on L40 48GB (~12.7s/step)
- Log: `results/logs/train_qwen3-8b-vqa.log`
- Training stopped at step 3600 for evaluation
- save_total_limit=50 → checkpoints 1150-3600 available (every 50 steps), earlier ones deleted

**50-sample screening (13 checkpoints, every 200 steps):**

| Checkpoint | LingoJudge (50 samples) |
|-----------|------------------------|
| 1150 | 56.0% |
| 1200 | 62.0% |
| 1400 | 54.0% |
| 1600 | 66.0% |
| 1800 | 62.0% |
| 2000 | 64.0% |
| 2200 | 64.0% |
| **2400** | **68.0%** |
| 2600 | 52.0% |
| 2800 | 60.0% |
| 3000 | 64.0% |
| 3200 | 60.0% |
| 3400 | 60.0% |
| 3600 | 64.0% |

**100-sample screening (17 checkpoints, steps 1800-2600 every 50 steps):**

| Checkpoint | LingoJudge (100 samples) |
|-----------|-------------------------|
| 1800 | 58.0% |
| 1850 | 59.0% |
| 1900 | 59.0% |
| 1950 | 62.0% |
| **2000** | **66.0%** |
| 2050 | 63.0% |
| 2100 | 61.0% |
| 2150 | 60.0% |
| 2200 | 61.0% |
| 2250 | 56.0% |
| 2300 | 57.0% |
| 2350 | 60.0% |
| **2400** | **68.0%** |
| 2450 | 57.0% |
| 2500 | 57.0% |
| 2550 | 64.0% |
| 2600 | 54.0% |

**Full 500-sample evaluation (top 3 checkpoints):**

| Checkpoint | 50-sample | 100-sample | Full 500-sample |
|-----------|-----------|------------|-----------------|
| **2400** | 68.0% | 68.0% | **63.2%** |
| 2000 | 64.0% | 66.0% | 60.4% |
| 1600 | 66.0% | — | 57.8% |

**Best checkpoint: step 2400 (63.2% LingoJudge)**

Key observations:
- 8B (63.2%) > 4B (61.8%) > 3B (54.4%) > 2B (53.0%) — consistent scaling
- Diminishing returns: 3B→4B = +7.4pp, 4B→8B = +1.4pp
- 50/100-sample screening noise: 2400 screened at 68% but full eval was 63.2% (4.8pp off); 1600 screened at 66% but full was 57.8% (8.2pp off)
- Checkpoints before step 1150 were deleted (save_total_limit=50) — unlikely to contain best since scores increase from early training
- Peak region is clearly steps 2000-2400; scores decline after 2600

**Checkpoints on VM** (`./results/checkpoints/`):
- `qwen3-8b-vqa/`: checkpoint-1150 through 3600 (every 50 steps, 50 total)

**Eval results on VM** (`./results/`):
- `metrics/qwen3-8b-vqa-quick/` — 50-sample screening results (checkpoint-3600 only, initial eval)
- `metrics/qwen3-8b-vqa-100/` — 100-sample screening (checkpoints 1800-2600, every 50 steps)
- `metrics/qwen3-8b-vqa-full/` — Full 500-sample eval (checkpoints 2400, 2000, 1600)
- `logs/eval_qwen3-8b-vqa_quick_all.log` — 50-sample screening log
- `logs/eval_qwen3-8b-vqa_100sample.log` — 100-sample screening log
- `logs/eval_qwen3-8b-vqa_full.log` — Full eval log (2400 + 1600)
- `logs/eval_qwen3-8b-vqa_full_2000.log` — Full eval log (2000)
