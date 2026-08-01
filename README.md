# Multi-Task Vision-Language Models for Autonomous Driving

Parameter-efficient fine-tuning of **Qwen2.5-VL** and **Qwen3-VL** (2B–8B) for three
autonomous driving tasks, plus a single unified model that handles all three via
prompt switching. Master's thesis project.

Everything is trained with **QLoRA** — a frozen 4-bit NF4 base with rank-16 LoRA
adapters — so each task costs roughly 130 MB of trained weights instead of a full
model copy, and every run fits on one 46 GB GPU.

| Task | Dataset | Metric | Prompt prefix |
|---|---|---|---|
| Visual grounding (referring object detection) | Talk2Car | AP50 @ IoU 0.5 | `[GROUNDING]` |
| Driving video QA | LingoQA | LingoJudge accuracy | `[VQA]` |
| Reasoning-conditioned trajectory prediction | CoVLA-mini | ADE / FDE (metres) | `[REASONING_TRAJECTORY]` |

---

## Results

### Visual grounding — Talk2Car

Full official test split, 2447 samples.

| Model | Checkpoint | AP50 (4-bit) | AP50 (bf16) |
|---|---|---|---|
| **Qwen3-VL-4B** | checkpoint-1200 | **81.00%** | — |
| Qwen3-VL-2B | checkpoint-800 | 73.52% | 77.28% |
| Qwen2.5-VL-3B | checkpoint-1200 | 73.52% | — |

Against published Talk2Car results:

| Method | AP50 |
|---|---|
| **Ours — Qwen3-VL-4B + QLoRA** | **81.00%** |
| VORAV (leaderboard) | 77.70% |
| **Ours — Qwen3-VL-2B + QLoRA** (bf16) | 77.28% |
| **Ours — Qwen2.5-VL-3B + QLoRA** | 73.52% |
| FA | 73.51% |
| Stacked VLBert | 71.00% |
| VL-Bert (base) | 63.10% |

### Driving VQA — LingoQA

500 evaluation questions, LingoJudge scoring, 4-bit inference.

| Model | Checkpoint | LingoJudge |
|---|---|---|
| **Qwen3-VL-8B** | checkpoint-2400 | **63.2** |
| Qwen3-VL-4B | checkpoint-2350 | 61.8 |
| Qwen2.5-VL-3B | checkpoint-150 | 54.4 |
| Qwen3-VL-2B | checkpoint-120 | 51.6 |

For context, the original LingoQA baseline (Vicuna-7B) reports 60.8 and later
methods reach 67–68.

### Trajectory prediction — CoVLA-mini

500 evaluation samples, custom 80/20 split.

| Model | Checkpoint | ADE@3s ↓ | FDE ↓ | Parse rate |
|---|---|---|---|---|
| Qwen3-VL-4B | checkpoint-1200 | **0.500 m** (median) / 3.594 m (mean) | 6.349 m (mean) | 93.4% |
| Qwen3-VL-2B | checkpoint-1500 | 0.590 m | 1.310 m | 100% |
| Qwen2.5-VL-3B | checkpoint-1900 | 0.612 m | 1.347 m | 100% |

Both statistics are given for the 4B model because 6.6% of its outputs contain no
parseable trajectory. The aggregate mean is set largely by those samples; the
median describes the 439 predictions that do parse, where the maximum error is
3.86 m. The 2B and 3B runs parsed every sample. For reference, a
constant-velocity baseline measured in the same run scores 0.959 m.

CoVLA-mini has no official split, so comparisons with published CoVLA numbers
(0.814 m with ground-truth captions, 0.933 m constant-velocity) are indicative
rather than strict.

### Unified multi-task model

One adapter serving all three tasks, evaluated on the full splits.

| Model | Checkpoint | Grounding AP50 | VQA | ADE@3s |
|---|---|---|---|---|
| Qwen3-VL-4B | checkpoint-3200 | 79.12% | 52.8 (4-bit) / 58.4 (bf16) | 0.705 m |
| Qwen2.5-VL-3B | checkpoint-1600 | 45.44% | 53.4 | 0.839 m |

Unified training trades single-task accuracy for one model covering all three
tasks. The cost is small for grounding on the 4B model and substantial on the 3B.

### Inference latency

Qwen3-VL-2B, merged bf16 weights, single NVIDIA L40:

| Task | Mean latency | Avg output tokens |
|---|---|---|
| VQA | 0.50 s | 15.5 |
| Grounding | 0.92 s | 32.7 |
| Trajectory | 5.91 s | 213.9 |

---

## On evaluation protocol

Two variables move these numbers materially, so both are stated everywhere above.

**Inference precision.** Loading the frozen base in 4-bit NF4 (matching training)
versus full bf16 changes results by several points. On Qwen3-VL-2B grounding
`checkpoint-800`, the same weights score 73.52% in 4-bit and 77.28% in bf16 — and
4-bit produced 21 unparseable bounding boxes out of 2447 where bf16 produced none.

**Sample count.** Quick 50-sample evaluations were used during development to
track progress. They are noisy and disagree with full-split evaluation: the
unified Qwen2.5-VL-3B model scores 60.0% grounding AP50 on 50 samples but 45.44%
on the full 2447-sample test set.

All figures in this README are full-split unless stated otherwise.
[`REPRODUCE.md`](REPRODUCE.md) records the precision and sample count behind every
individual number, and documents where results disagree with the thesis write-up.

---

## Trained adapters

Published on the Hugging Face Hub, grouped by task, one subfolder per model size:

| Task | Repository |
|---|---|
| Grounding | [`leonardosalem/qwen-vl-talk2car-grounding`](https://huggingface.co/leonardosalem/qwen-vl-talk2car-grounding) |
| VQA | [`leonardosalem/qwen-vl-lingoqa-vqa`](https://huggingface.co/leonardosalem/qwen-vl-lingoqa-vqa) |
| Trajectory | [`leonardosalem/qwen-vl-covla-trajectory`](https://huggingface.co/leonardosalem/qwen-vl-covla-trajectory) |
| Multi-task | [`leonardosalem/qwen-vl-driving-multitask`](https://huggingface.co/leonardosalem/qwen-vl-driving-multitask) |

```python
from peft import PeftModel
from transformers import Qwen3VLForConditionalGeneration

base = "Qwen/Qwen3-VL-4B-Instruct"
model = Qwen3VLForConditionalGeneration.from_pretrained(base, dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(
    model, "leonardosalem/qwen-vl-talk2car-grounding", subfolder="qwen3-4b"
)
```

---

## Repository layout

```
configs/
  experiments/    LLaMA-Factory training configs, one per model x task
  inference/      matching inference configs
scripts/
  train_*.py                 training orchestrators (grounding early-stops on val AP50)
  eval_*.py                  per-task evaluation
  benchmark_latency*.py      inference latency measurement
  data_processing/           dataset conversion to ShareGPT format
evaluation/
  eval_grounding.py          AP50 / IoU
  eval_vqa.py                LingoJudge
  eval_trajectory.py         ADE / FDE
  generate_tables.py         regenerates the thesis result tables
  lingoqa_benchmark/         official LingoJudge scorer
data/
  dataset_info.json          split registry
  processed/                 validation and test splits (training splits are regenerated)
results/
  metrics/                   every evaluation result
  predictions/               raw model outputs, enough to recompute metrics without a GPU
  logs/                      training and evaluation logs
```

## Training configuration

| Model | Template | Batch size | Grad accum |
|---|---|---|---|
| Qwen2.5-VL-3B-Instruct | `qwen2_vl` | 4 | 4 |
| Qwen3-VL-2B-Instruct | `qwen3_vl` | 4 | 4 |
| Qwen3-VL-4B-Instruct | `qwen3_vl` | 4 | 4 |
| Qwen3-VL-8B-Instruct | `qwen3_vl` | 2 | 8 |

Shared settings: LoRA rank 16, alpha 32, dropout 0.05, `lora_target: all`,
learning rate 1e-4, cosine schedule with 5% warmup, `paged_adamw_8bit`,
gradient checkpointing, bf16 compute, seed 42.

## Quick start

```bash
conda create -n ad-vlm python=3.11 -y && conda activate ad-vlm
pip install -r requirements_vm.txt

# train
python scripts/train_with_eval_grounding.py \
    --config configs/experiments/qwen3-4b_grounding_qlora.yaml --patience 5

# evaluate
python scripts/eval_grounding_test.py --model qwen3-4b --checkpoint 1200 --precision bf16
```

Full setup, dataset preparation and per-result commands: [`REPRODUCE.md`](REPRODUCE.md).

Requires `torch 2.6`, `transformers >= 4.57` (for Qwen3-VL), `peft`, `bitsandbytes`
and `llamafactory`. Trained on a single NVIDIA L40 (46 GB).

## Datasets

| Dataset | Task | Source |
|---|---|---|
| Talk2Car | grounding | https://github.com/talk2car/Talk2Car |
| LingoQA | VQA | https://github.com/wayveai/LingoQA |
| CoVLA-mini | trajectory | https://turingmotors.github.io/covla-ad/ |

Raw data is not included; `scripts/data_processing/` converts each source into
LLaMA-Factory ShareGPT format.
