#!/usr/bin/env python3
"""Quick standalone Lingo-Judge eval on a VQA checkpoint."""
import json, os, sys, time, yaml, subprocess
import numpy as np

PROJECT = '.'
os.chdir(PROJECT)

CHECKPOINT = 'results/checkpoints/qwen2.5-3b_vqa_qlora/checkpoint-200'
VAL_SUBSET = 'data/processed/vqa_val_subset.json'
CONFIG = 'configs/experiments/qwen2.5-3b_vqa_qlora.yaml'
PRED_DIR = 'results/predictions/vqa_step200_eval'

# Load base config for model settings
with open(CONFIG) as f:
    config = yaml.safe_load(f)

# Step 1: Run inference on val subset
print("=" * 60)
print(f"INFERENCE on 2K val subset using checkpoint-200")
print("=" * 60)

pred_config = {
    "stage": "sft",
    "do_predict": True,
    "predict_with_generate": True,
    "model_name_or_path": config["model_name_or_path"],
    "adapter_name_or_path": CHECKPOINT,
    "template": config["template"],
    "finetuning_type": "lora",
    "dataset_dir": "data",
    "eval_dataset": "vqa_val_subset",
    "cutoff_len": config.get("cutoff_len", 4096),
    "max_new_tokens": 256,
    "preprocessing_num_workers": 24,
    "output_dir": PRED_DIR,
    "overwrite_output_dir": True,
    "per_device_eval_batch_size": 4,
    "bf16": True,
    "flash_attn": "auto",
    "quantization_bit": config.get("quantization_bit", 4),
    "quantization_method": config.get("quantization_method", "bitsandbytes"),
}
if "image_max_pixels" in config:
    pred_config["image_max_pixels"] = config["image_max_pixels"]
if "default_system" in config:
    pred_config["default_system"] = config["default_system"]

os.makedirs(PRED_DIR, exist_ok=True)
config_path = os.path.join(PRED_DIR, "predict_config.yaml")
with open(config_path, "w") as f:
    yaml.dump(pred_config, f)

t0 = time.time()
result = subprocess.run(["llamafactory-cli", "train", config_path])
t_infer = time.time() - t0

pred_file = os.path.join(PRED_DIR, "generated_predictions.jsonl")
if result.returncode != 0 or not os.path.exists(pred_file):
    print(f"ERROR: Inference failed")
    sys.exit(1)

print(f"\nInference done in {t_infer/60:.1f} min")

# Step 2: Score with Lingo-Judge
print("\n" + "=" * 60)
print("SCORING with Lingo-Judge")
print("=" * 60)

# Load predictions
preds = []
labels = []
with open(pred_file) as f:
    for line in f:
        data = json.loads(line)
        preds.append(data.get("predict", ""))
        labels.append(data.get("label", ""))

# Load val subset for questions
with open(VAL_SUBSET) as f:
    val_data = json.load(f)

print(f"Predictions: {len(preds)}, Val samples: {len(val_data)}")

# Import and load Lingo-Judge
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

judge_name = "wayveai/Lingo-Judge"
tokenizer = AutoTokenizer.from_pretrained(judge_name)
model = AutoModelForSequenceClassification.from_pretrained(judge_name)
model.eval().to("cuda:0")
print("Lingo-Judge loaded")

n = min(len(preds), len(val_data))
correct = 0
total = 0
scores = []

t0 = time.time()
for i in range(n):
    # Extract question
    human_msg = val_data[i]["conversations"][0]["value"]
    question = human_msg.replace("<image>", "").replace("[VQA]", "").strip()
    
    prediction = preds[i].lower().strip()
    reference = labels[i].lower().strip()
    
    text = f"{tokenizer.cls_token}\nQuestion: {question}\nAnswer: {reference}\nStudent: {prediction}"
    
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda:0")
    with torch.no_grad():
        logit = model(**inputs).logits.squeeze(-1).item()
    
    scores.append(logit)
    if logit > 0.0:
        correct += 1
    total += 1
    
    if total % 200 == 0:
        print(f"  Scored {total}/{n} ... running accuracy: {correct/total*100:.1f}%")

t_score = time.time() - t0
accuracy = correct / total if total > 0 else 0

print(f"\n{'=' * 60}")
print(f"CHECKPOINT-200 RESULTS")
print(f"{'=' * 60}")
print(f"Val Lingo-Judge Accuracy: {accuracy*100:.2f}% ({correct}/{total})")
print(f"Mean score: {np.mean(scores):.4f}")
print(f"Inference time: {t_infer/60:.1f} min")
print(f"Scoring time: {t_score/60:.1f} min")
print(f"\nFor reference:")
print(f"  Zero-shot baseline: 45.00%")
print(f"  GPT-4V zero-shot: 59.6%")
print(f"  LingoQA baseline (fine-tuned): 60.8%")

# Save
metrics = {
    "checkpoint": CHECKPOINT,
    "step": 200,
    "val_lingo_judge_accuracy": accuracy,
    "val_lingo_judge_correct": correct,
    "val_lingo_judge_total": total,
    "val_mean_score": float(np.mean(scores)),
    "inference_min": round(t_infer/60, 1),
    "scoring_min": round(t_score/60, 1),
}
os.makedirs("results/metrics", exist_ok=True)
with open("results/metrics/vqa_step200_eval.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\nSaved to results/metrics/vqa_step200_eval.json")
