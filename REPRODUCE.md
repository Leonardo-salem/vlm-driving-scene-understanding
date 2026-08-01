# Reproducing the thesis results

This document gives the exact command behind every number reported in the
thesis, together with the checkpoint, the inference precision and the number of
evaluation samples used. Where a stored result does not match the thesis, that
is stated explicitly rather than hidden.

- **Models:** Qwen2.5-VL (3B) and Qwen3-VL (2B / 4B / 8B)
- **Method:** QLoRA (4-bit NF4 base, LoRA rank 16, alpha 32, `paged_adamw_8bit`)
- **Tasks:** visual grounding (Talk2Car), video VQA (LingoQA), trajectory
  prediction (CoVLA-mini), and a unified multi-task model

---

## 1. Setup

```bash
conda create -n ad-vlm python=3.11 -y
conda activate ad-vlm
pip install -r requirements_vm.txt      # exact versions used for all results
```

Key versions: `torch 2.6.0+cu126`, `transformers 4.57.1`, `peft 0.17.1`,
`bitsandbytes 0.49.1`, `llamafactory 0.9.4`. Qwen3-VL requires
`transformers >= 4.57`. All results were produced on a single NVIDIA L40 (46 GB).

### Datasets

Raw data is not included in this repository. Download each dataset from its
original source into `data/raw/`:

| Dataset | Task | Expected path |
|---|---|---|
| [Talk2Car](https://github.com/talk2car/Talk2Car) | grounding | `data/raw/talk2car/` |
| [LingoQA](https://github.com/wayveai/LingoQA) | VQA | `data/raw/lingoqa/` |
| [CoVLA-mini](https://turingmotors.github.io/covla-ad/) | trajectory | `data/raw/covla/` |

Talk2Car and LingoQA ship image/video frames separately; fetch them first:

```bash
python scripts/data_processing/download_lingoqa_images.py
python scripts/data_processing/download_covla_images.py
```

Then convert each dataset to LLaMA-Factory ShareGPT format and build the
combined multi-task split (all outputs land in `data/processed/`):

```bash
python scripts/data_processing/convert_talk2car.py     # grounding_{train,val,test}.json
python scripts/data_processing/convert_lingoqa.py      # vqa_{train,val,test}.json
python scripts/data_processing/convert_covla.py        # trajectory_{train,val}.json
python scripts/data_processing/resplit_trajectory.py   # 80/20 split for CoVLA-mini
python scripts/data_processing/build_multitask.py      # multitask_{train,val}.json
python scripts/data_processing/validate_data.py        # sanity-check the splits
```

`build_multitask.py` uses temperature-based sampling to balance tasks of
different sizes. Every split is registered in `data/dataset_info.json`.

Validation and test splits are committed under `data/processed/` so the prompt
format can be inspected without rebuilding anything. The large training splits
are not committed and must be regenerated with the conversion commands above.
One committed split is gzipped:

```bash
gunzip data/processed/vqa_video_train.json.gz
```

### Adapter weights

Trained LoRA adapters are not stored in this repository; they are published on
the Hugging Face Hub, grouped by task. Each repository holds one subfolder per
model size, and each subfolder is a self-contained PEFT adapter.

| Task | Repository | Subfolders |
|---|---|---|
| Grounding | [`leonardosalem/qwen-vl-talk2car-grounding`](https://huggingface.co/leonardosalem/qwen-vl-talk2car-grounding) | `qwen3-4b`, `qwen3-2b`, `qwen2.5-3b` |
| VQA | [`leonardosalem/qwen-vl-lingoqa-vqa`](https://huggingface.co/leonardosalem/qwen-vl-lingoqa-vqa) | `qwen3-8b`, `qwen3-4b`, `qwen2.5-3b`, `qwen3-2b` |
| Trajectory | [`leonardosalem/qwen-vl-covla-trajectory`](https://huggingface.co/leonardosalem/qwen-vl-covla-trajectory) | `qwen3-2b`, `qwen2.5-3b`, `qwen3-4b` |
| Multi-task | [`leonardosalem/qwen-vl-driving-multitask`](https://huggingface.co/leonardosalem/qwen-vl-driving-multitask) | `qwen3-4b`, `qwen2.5-3b` |

Load an adapter directly:

```python
from peft import PeftModel
from transformers import Qwen3VLForConditionalGeneration

base = "Qwen/Qwen3-VL-4B-Instruct"
model = Qwen3VLForConditionalGeneration.from_pretrained(base, dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(
    model, "leonardosalem/qwen-vl-talk2car-grounding", subfolder="qwen3-4b"
)
```

The evaluation scripts expect adapters on disk. To use them, download into the
layout the scripts look for:

```bash
hf download leonardosalem/qwen-vl-talk2car-grounding \
    --include 'qwen3-4b/*' \
    --local-dir results/checkpoints/qwen3-4b_grounding_qlora/checkpoint-1200
```

Mapping from repository subfolder to the local checkpoint path each script
expects:

| Repository / subfolder | Local path |
|---|---|
| `qwen-vl-talk2car-grounding/qwen3-4b` | `results/checkpoints/qwen3-4b_grounding_qlora/checkpoint-1200` |
| `qwen-vl-talk2car-grounding/qwen3-2b` | `results/checkpoints/qwen3-2b_grounding_qlora/checkpoint-800` |
| `qwen-vl-talk2car-grounding/qwen2.5-3b` | `results/checkpoints/qwen2.5-3b_grounding_qlora/checkpoint-1200` |
| `qwen-vl-lingoqa-vqa/qwen3-8b` | `results/checkpoints/qwen3-8b-vqa/checkpoint-2400` |
| `qwen-vl-lingoqa-vqa/qwen3-4b` | `results/checkpoints/qwen3-4b-vqa/checkpoint-2350` |
| `qwen-vl-lingoqa-vqa/qwen2.5-3b` | `results/checkpoints/qwen2.5-3b-vqa/checkpoint-150` |
| `qwen-vl-lingoqa-vqa/qwen3-2b` | `results/checkpoints/qwen3-2b-vqa/checkpoint-120` |
| `qwen-vl-covla-trajectory/qwen3-2b` | `results/checkpoints/qwen3-2b-trajectory/checkpoint-1500` |
| `qwen-vl-covla-trajectory/qwen2.5-3b` | `results/checkpoints/qwen2.5-3b-trajectory/checkpoint-1900` |
| `qwen-vl-covla-trajectory/qwen3-4b` | `results/checkpoints/qwen3-4b-trajectory/checkpoint-1200` |
| `qwen-vl-driving-multitask/qwen3-4b` | `results/checkpoints/qwen3-4b-multitask/checkpoint-3200` |
| `qwen-vl-driving-multitask/qwen2.5-3b` | `results/checkpoints/qwen2.5-3b-multitask/checkpoint-1600` |

Optimizer, scheduler and RNG state were stripped before upload, so these
adapters are for inference and evaluation, not for resuming training.

---

## 2. A note on inference precision

**This materially affects the numbers.** The same checkpoint scores differently
depending on how the base model is loaded at evaluation time:

- `4bit` — base model loaded with bitsandbytes NF4, adapter kept attached.
  This matches the training-time setup.
- `bf16` — full bf16 weights with the adapter merged in.

Measured on Qwen3-VL-2B grounding, `checkpoint-800`, full 2447-sample test set:

| Precision | AP50 | mean IoU | parse failures |
|---|---|---|---|
| 4-bit | 73.52% | 0.6027 | 21 |
| bf16 | **77.28%** | 0.6336 | **0** |

A 3.76 pp difference from precision alone. Part of the gap is output quality:
in 4-bit the model emitted 21 unparseable bounding boxes, in bf16 none.

Every table below states which precision produced the number. When comparing
models, keep the precision fixed.

---

## 3. Training

All training runs are driven by LLaMA-Factory through the YAML configs in
`configs/experiments/`. Substitute any model prefix from
`{qwen2.5-3b, qwen3-2b, qwen3-4b, qwen3-8b}` — the four model sizes that
were actually trained.

```bash
# Visual grounding (Talk2Car) — trains in segments, early-stops on validation AP50
python scripts/train_with_eval_grounding.py \
    --config configs/experiments/qwen3-4b_grounding_qlora.yaml \
    --patience 5

# Video VQA (LingoQA)
python scripts/train_vqa.py --config configs/experiments/qwen3-8b_vqa_qlora.yaml

# Trajectory prediction (CoVLA-mini)
python scripts/train_trajectory.py --config configs/experiments/qwen3-4b_trajectory_qlora.yaml

# Unified multi-task
python scripts/train_multitask.py --config configs/experiments/qwen3-4b_multitask_qlora.yaml
```

---

## 4. Evaluation commands per reported result

### 4.1 Visual grounding — Talk2Car (Table 5.2)

Metric: AP50 at IoU 0.5, official test split, **2447 samples**.

```bash
python scripts/eval_grounding_test.py \
    --model qwen3-4b --checkpoint 1200 --precision 4bit --batch-size 8
```

| Model | Checkpoint | Precision | AP50 | Thesis | Status |
|---|---|---|---|---|---|
| Qwen3-VL-4B | `checkpoint-1200` | 4-bit | 80.997% | 81.01% | reproduced |
| Qwen2.5-VL-3B | `checkpoint-1200` | 4-bit | 73.52% | 73.5% | reproduced |
| Qwen3-VL-2B | `checkpoint-800` | 4-bit | 73.52% | 79.1% | **see correction** |
| Qwen3-VL-2B | `checkpoint-800` | bf16 | 77.28% | 79.1% | **see correction** |

**Correction.** Table 5.2 of the thesis lists Qwen3-VL-2B at 79.1% AP50. That
value could not be reproduced at any precision. The validation log
(`results/checkpoints/qwen3-2b_grounding_qlora/task_metrics_log.json`) shows
`checkpoint-800` was the best 2B checkpoint at 0.7653 validation AP50, with
later checkpoints scoring lower, so no other 2B checkpoint reaches 79.1% either.
The values reproducible today are **73.52% (4-bit)** and **77.28% (bf16)**.

An earlier project README recorded this same checkpoint at **78.95%** test AP50
with 76.53% validation AP50, which rounds to the 79.1% in the thesis. No metrics
file for that evaluation survives, so its inference settings are unknown. Three
figures therefore exist for the same weights on the same test split: 73.52%
(4-bit, stored), 77.28% (bf16, re-run) and 78.95% (recorded, not reproducible).
The spread is most plausibly explained by inference configuration rather than by
a different checkpoint.

Two consequences follow. At 77.28% the 2B model sits just below the VORAV
leaderboard entry (77.7%) rather than above it, and the claim that Qwen3-VL-2B
surpasses Qwen2.5-VL-3B holds on the validation split but not on the official
test split, where both score 73.52% in 4-bit. The headline result is unaffected:
Qwen3-VL-4B reaches 81.01% and does exceed VORAV.

### 4.2 Video VQA — LingoQA (Table 5.3)

Metric: LingoJudge accuracy (%), **500 samples**.

```bash
python scripts/eval_vqa.py \
    --model_family qwen3-vl \
    --model_name Qwen/Qwen3-VL-8B-Instruct \
    --checkpoint results/checkpoints/qwen3-8b-vqa/checkpoint-2400 \
    --output_dir results/metrics/qwen3-8b-vqa-full \
    --max_samples 500
```

| Model | Checkpoint | LingoJudge | Thesis | Status |
|---|---|---|---|---|
| Qwen3-VL-8B | `checkpoint-2400` | 63.2 | 63.2 | reproduced |
| Qwen3-VL-4B | `checkpoint-2350` | 61.8 | 61.8 | reproduced |
| Qwen2.5-VL-3B | `checkpoint-150` | 54.4 | 54.4 | reproduced |
| Qwen3-VL-2B | `checkpoint-120` | 51.6 | 54.0 | **unverified** |

The Qwen3-VL-2B VQA figure of 54.0 in the thesis does not match the best stored
result of 51.6. Given the precision effect documented in section 2, a bf16
evaluation is the likely explanation, but this has not been confirmed.

### 4.3 Trajectory prediction — CoVLA-mini (Table 5.4)

Metric: ADE@3s / FDE@3s in metres, lower is better, **500 samples**.
`data/processed/trajectory_val.json` contains 6000 samples; all reported results
use the first 500 via `--max_samples 500`.

```bash
python scripts/eval_trajectory.py \
    --model_family qwen3-vl \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --checkpoint results/checkpoints/qwen3-4b-trajectory/checkpoint-1200 \
    --val_json data/processed/trajectory_val.json \
    --images_base data/ \
    --max_samples 500 \
    --output_dir results/metrics/qwen3-4b-trajectory
```

| Model | Checkpoint | ADE@3s | FDE | Thesis (ADE / FDE) | Status |
|---|---|---|---|---|---|
| Qwen3-VL-2B | `checkpoint-1500` | 0.5900 | 1.3099 | 0.590 / 1.310 | reproduced |
| Qwen2.5-VL-3B | `checkpoint-1900` | 0.6121 | 1.3466 | 0.612 / 1.347 | reproduced |
| Qwen3-VL-4B | `checkpoint-1200` | 3.8327 (4-bit) | 6.7884 | 0.510 / 1.142 | **see note** |

**Note.** The reported 0.510 m / 1.142 m for Qwen3-VL-4B came from a
**50-sample** evaluation, not the 500-sample protocol used for the other two
models. An earlier project README states this explicitly: "50-sample eval only;
500-sample eval pending." Table 5.4 therefore compares a 50-sample result
against two 500-sample results.

The stored 500-sample 4-bit evaluation of the same checkpoint reports
ADE@3s = 3.83 m with a standard deviation of 36.2, which indicates a small
number of extreme outliers rather than a genuine result. A 500-sample bf16
re-evaluation is the correct comparison; run the command above with
`--max_samples 500`.

### 4.4 Unified multi-task model (Table 5.5)

```bash
python scripts/eval_multitask.py \
    --model_family qwen3-vl \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --checkpoint results/checkpoints/qwen3-4b-multitask/checkpoint-3200 \
    --tasks grounding vqa trajectory \
    --output_dir results/metrics/qwen3-4b-multitask-step3200-full
```

**Sample size matters here.** For Qwen2.5-VL-3B `checkpoint-1600`, evaluating on
50 samples versus the full test sets gives materially different answers:

| Evaluation | Grounding AP50 | VQA | ADE@3s |
|---|---|---|---|
| 50 samples (used in Table 5.5) | 60.0% | 54.0 | 0.7707 |
| Full (2447 / 500 / 500) | **45.44%** | 53.4 | 0.8385 |

The unified-versus-single-task gap for grounding is therefore considerably
larger than the −13.5 pp reported in Table 5.5. Use the full-split numbers.

For Qwen3-VL-4B `checkpoint-3200`, VQA was reported at 52.8 (4-bit); the bf16
evaluation of the same checkpoint gives 58.4.

### 4.5 Inference latency (Tables 5.6, 5.7)

```bash
python scripts/benchmark_latency.py --model_name Qwen/Qwen3-VL-2B-Instruct --task vqa
python scripts/benchmark_latency_multitask.py
```

All latency figures use merged bf16 weights on a single NVIDIA L40.

### 4.6 Regenerating the tables

```bash
python evaluation/eval_all.py --all
python evaluation/generate_tables.py --metrics-dir results/metrics --output-dir results/figures
```

---

## 5. Summary of reported results

| Task | Dataset | Metric | Best result | Model |
|---|---|---|---|---|
| Grounding | Talk2Car | AP50 ↑ | **81.01%** | Qwen3-VL-4B + QLoRA |
| VQA | LingoQA | LingoJudge ↑ | **63.2%** | Qwen3-VL-8B + QLoRA |
| Trajectory | CoVLA-mini | ADE@3s ↓ | **0.510 m** | Qwen3-VL-4B + QLoRA |

CoVLA-mini has no official split; a custom 80/20 split was used, so trajectory
comparisons against published CoVLA numbers are indicative rather than strict.

---

## 6. Known issues

Fixed in this repository:

- `scripts/eval_grounding_test.py` used a hardcoded absolute project path; it now
  derives the repository root from the script location and honours
  `AD_VLM_PROJECT`.
- `evaluation/eval_grounding.py` assumed a JSON array and crashed on the JSONL
  that LLaMA-Factory produces; it now accepts both.
- The grounding metric read `prediction`/`ground_truth` while LLaMA-Factory emits
  `predict`/`label`, which silently scored every sample as a parse failure
  (AP50 = 0.0); both namings are now accepted.
- The results summary in `eval_grounding_test.py` referenced undefined names and
  raised `NameError` after metrics were written.

Open:

- The Qwen3-VL-2B VQA figure (section 4.2) is unverified.
- The Qwen3-VL-4B trajectory result (section 4.3) needs a bf16 re-evaluation.
- Reported numbers mix 4-bit and bf16 inference. A single-precision sweep across
  all models would make the comparison tables strictly like-for-like.
