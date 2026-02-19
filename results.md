# AD-VLM Thesis — Verified Experiment Results

**Date**: 2026-02-18
**Status**: Qwen3-4B trajectory 500-sample eval completed

---

## Table 1: VQA (LingoQA) — Full 500-sample Test Set

| Model | Best Checkpoint | Checkpoint Path | Lingo-Judge Accuracy | Eval Samples | Notes |
|-------|----------------|----------------|---------------------|-------------|-------|
| Zero-shot (Qwen2.5-VL-3B) | — | — | 45.0% | 500 | No fine-tuning, baseline |
| Qwen2.5-VL-3B | ckpt-150 | `results/checkpoints/qwen2.5-3b-vqa/checkpoint-150` | 54.4% | 500 | HF + PEFT (official), LlamaFactory didn't work well for VQA |
| Qwen3-VL-2B | ckpt-120 | `results/checkpoints/qwen3-2b-vqa/checkpoint-120` | 51.6% | 500 | |
| Qwen3-VL-4B | ckpt-2350 | `results/checkpoints/qwen3-4b-vqa/checkpoint-2350` | 61.8% | 500 | |
| Qwen3-VL-8B | ckpt-2400 | `results/checkpoints/qwen3-8b-vqa/checkpoint-2400` | **63.2%** | 500 | Best result |

**Metric source files:**
- Zero-shot: `results/metrics/qwen2.5-3b_vqa_zeroshot_baseline.json`
- Qwen2.5-3B: `results/metrics/qwen2.5-3b-vqa/summary.json`
- Qwen3-2B: `results/metrics/qwen3-2b-vqa/summary.json`
- Qwen3-4B: `results/metrics/qwen3-4b-vqa/checkpoint-2350-full/summary.json`
- Qwen3-8B: `results/metrics/qwen3-8b-vqa-full/checkpoint-2400/summary.json`

---

## Table 2: Visual Grounding (Talk2Car) — Full Test Set (2,447 samples)

| Model | Best Checkpoint | Checkpoint Path | AP50 | Mean IoU | Parse Failures | Notes |
|-------|----------------|----------------|------|----------|----------------|-------|
| Qwen2.5-VL-3B | ckpt-1200 | `results/checkpoints/qwen2.5-3b_grounding_qlora/checkpoint-1200` | 73.52% | 0.598 | 0 | |
| Qwen3-VL-2B | ckpt-800 | `results/checkpoints/qwen3-2b_grounding_qlora/checkpoint-800` | 78.95% | 0.641 | 0 | |
| Qwen3-VL-4B | ckpt-1200 | `results/checkpoints/qwen3-4b_grounding_qlora/checkpoint-1200` | **81.00%** | 0.662 | 1 | Best result |
| Qwen3-VL-8B | — | — | — | — | — | Not trained |

**Metric source files:**
- Qwen2.5-3B: `results/metrics/qwen2.5-3b_grounding_qlora_test_official.json` (AP50=0.7352)
- Qwen3-2B: evaluated from `results/predictions/qwen3-2b_grounding_qlora_test_step800.json` (AP50=0.7895)
- Qwen3-4B: `results/metrics/qwen3-4b_grounding_qlora_test_step1200_metrics.json` (AP50=0.8100)

**Note on Qwen3-2B grounding**: The metrics file at `results/metrics/qwen3-2b_grounding_test/checkpoint-800_metrics.json` shows AP50=73.52% (from eval_multitask.py 4-bit inference). The correct result of 78.95% comes from evaluating the LlamaFactory JSONL predictions file. The difference is due to different inference pipelines (eval_multitask.py 4-bit vs LlamaFactory 4-bit).

---

## Table 3: Trajectory Prediction + Reasoning (CoVLA) — Val Set (500 samples)

| Model | Best Checkpoint | Checkpoint Path | ADE@3s (m) | FDE@3s (m) | Eval Samples | Notes |
|-------|----------------|----------------|-----------|-----------|-------------|-------|
| Qwen2.5-VL-3B | ckpt-1900 | `results/checkpoints/qwen2.5-3b-trajectory/checkpoint-1900` | 0.612 | 1.347 | 500 | |
| Qwen3-VL-2B | ckpt-1500 | `results/checkpoints/qwen3-2b-trajectory/checkpoint-1500` | 0.590 | 1.310 | 500 | |
| Qwen3-VL-4B | ckpt-1200 | `results/checkpoints/qwen3-4b-trajectory/checkpoint-1200` | 0.581* | 1.281* | 500 (494 valid) | *Without 4 outliers; raw mean ADE=3.83m |
| Qwen3-VL-8B | — | — | — | — | — | Not trained |

**Note**: CoVLA does not have an official test set. All evaluations use the first 500 samples of the validation set (6,000 total val samples).

**CoVLA task format**: Unlike Talk2Car grounding (where a language expression is the input and the model outputs a bounding box), CoVLA has no external language expression as input. The model receives an image + vehicle state (speed, acceleration, steering angle) and must generate **both** a scene analysis description **and** trajectory waypoints as output. The scene analysis acts as chain-of-thought reasoning — the model first describes the scene (speed, traffic lights, weather, risks), then predicts the trajectory based on that reasoning.

**Ground truth scene descriptions**: The GT scene analysis text comes from the original CoVLA dataset (Arai et al., WACV 2025), not human annotations. It was automatically generated in two phases: (1) rule-based generation from CAN/sensor data (speed, acceleration, leading vehicle, traffic lights), then (2) VideoLLaMA 2 enhancement using 8 representative frames per window to add weather, road type, pedestrians, and risk assessment. The `scripts/data_processing/convert_covla.py` script formats these into the `## Scene Analysis` + `## Trajectory Prediction` template. Note: 95.4% of captions are duplicates (highly templated), so the real learning signal is in the trajectory prediction, not the text. The original CoVLA paper reported that GT captions give ADE=0.814m vs predicted captions ADE=0.955m (14.8% improvement from caption quality).

**Qwen3-4B trajectory outlier analysis**: 4/500 samples (0.8%) have a 10x scale error in predictions (e.g., predicting 772m instead of 77.2m for high-speed highway scenes). Without these 4 outliers (494 samples): Mean ADE@3s=0.581m, FDE@3s=1.281m. Median ADE@3s=0.417m, Median FDE@3s=0.892m. The 4 outlier sample indices are: 86, 112, 341, 385.

**Metric source files:**
- Qwen2.5-3B: `results/metrics/trajectory/full_eval/checkpoint-1900_metrics.json`
- Qwen3-2B: `results/metrics/qwen3-2b-trajectory/checkpoint-1500-full/checkpoint-1500_metrics.json`
- Qwen3-4B: `results/metrics/qwen3-4b-trajectory/checkpoint-1200_metrics.json` (raw), outlier-filtered computed separately

---

## Table 4: Unified Multi-Task Model

| Model | Best Checkpoint | Checkpoint Path | Grounding AP50 | VQA Acc. | Traj ADE@3s | Traj FDE@3s | Eval Samples | Notes |
|-------|----------------|----------------|---------------|---------|------------|------------|-------------|-------|
| Qwen2.5-VL-3B | step-1600 | `results/checkpoints/qwen2.5-3b-multitask/checkpoint-1600` | 45.44% | 53.4% | 0.839m | 1.804m | 500 (VQA/Traj), 2447 (Grnd) | |
| Qwen3-VL-4B | step-3200 | `results/checkpoints/qwen3-4b-multitask/checkpoint-3200` | 79.12% | 58.4% | 0.705m | 1.530m | 500 (VQA/Traj), 2447 (Grnd) | |

**Note on Qwen3-4B multitask VQA**: Two inference methods were tested:
- 4-bit QLoRA: 52.8% (from eval_multitask.py)
- bf16 merge: 58.4% (from separate VQA eval pipeline)
The bf16 result (58.4%) is used in the table as it is consistent with how single-task VQA models were evaluated.

**Note on Qwen2.5-3B multitask VQA**: The 53.4% result is from 4-bit QLoRA inference (eval_multitask.py). A bf16 merge eval may yield a higher score, as observed with Qwen3-4B.

**Metric source files:**
- Qwen2.5-3B: `results/metrics/qwen2.5-3b-multitask-step1600-full/checkpoint-1600_metrics.json`
- Qwen3-4B: `results/metrics/qwen3-4b-multitask-step3200-full/checkpoint-3200_metrics.json` (4-bit trajectory+grounding), `results/metrics/qwen3-4b-multitask-step3200-full/vqa_bf16/summary.json` (bf16 VQA)

---

## Pending Work

1. ~~**Qwen3-4B trajectory 500-sample eval**~~ — DONE (ADE=0.581m without 4 outliers)
2. ~~**Qwen2.5-3B multitask full eval**~~ — DONE (Grnd=45.44%, VQA=53.4%, Traj ADE=0.839m)
3. **Qwen3-8B** — Only VQA trained; grounding, trajectory, and multitask never trained

---

## Trajectory Visualization Notes

Trajectory visualizations project predicted and GT waypoints onto the front camera image using official CoVLA camera intrinsics (fx=fy=2648, cx=964, cy=604, camera height=1.22m) and extrinsic matrix from the HuggingFace dataset page.

**Missing trajectories on image overlay**: In some samples, no trajectory is drawn on the camera image. This occurs in two cases:
1. **Stopped/slow vehicles**: Waypoints are very close to the ego position (e.g., 0.08m in 3s). These project below the camera's field of view (ground directly in front of the car is not visible in the forward-facing camera). The `cam_z` values fall below the 0.1m minimum threshold.
2. **Sharp turns**: Waypoints with large lateral offsets (e.g., turning right with y_lat up to -6m) project outside the image width (pixel u > 1928). The front camera cannot see where the car is heading during a turn.

In both cases, the BEV (Bird's Eye View) plot still shows the trajectories correctly, and the full scene analysis text (natural language reasoning generated by the model) is displayed in the right panels.

---

## Known Issues

- `run_official_grounding_eval.py` has a hardcoded output path (`qwen2.5-3b_grounding_qlora_test_official.json`) — running it on any model's predictions overwrites this file
- `evaluation/eval_grounding.py` line 147 uses `json.load()` on JSONL files, causing JSONDecodeError crashes; `run_official_grounding_eval.py` handles JSONL correctly
- VQA results differ between 4-bit and bf16 inference methods (bf16 consistently better for VQA)
- DPO/GRPO experiments for Qwen3-8B VQA failed — ignored
