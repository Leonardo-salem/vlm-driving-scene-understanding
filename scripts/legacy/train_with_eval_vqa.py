#!/usr/bin/env python3
"""
Training orchestrator for VQA (Visual Question Answering) on LingoQA.

Trains using LLaMA-Factory in segments, computing Lingo-Judge accuracy on a
validation subset at each evaluation step. Optionally cross-validates against
the official LingoQA benchmark (500 test questions).

Primary metric: Lingo-Judge accuracy (wayveai/Lingo-Judge DeBERTa-v3 classifier)
    - Correct if logit > 0.0 (sigmoid > 0.5)
    - Multi-reference: max logit across reference answers
    - 95% agreement with human evaluators

Supports both video format (<video> tag) and image format (5x <image> tags).
Automatically detects format from the training config's dataset name.

Dataset: LingoQA (393K train / 20.7K val / 500 test)
Task prefix: [VQA]

SOTA to beat: 60.8% (LingoQA baseline, Vicuna-1.5-7B, 5 frames)
Human ceiling: 96.6% (5 frames)

Usage:
    # Fresh training run (video format v2)
    python scripts/train_with_eval_vqa.py \
        --config configs/experiments/qwen2.5-3b_vqa_v2_qlora.yaml \
        --patience 8

    # Resume from last checkpoint
    python scripts/train_with_eval_vqa.py \
        --config configs/experiments/qwen2.5-3b_vqa_v2_qlora.yaml \
        --patience 8 --resume

    # Also run official benchmark on test set at each eval step
    python scripts/train_with_eval_vqa.py \
        --config configs/experiments/qwen2.5-3b_vqa_v2_qlora.yaml \
        --patience 8 --run-official-benchmark
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import yaml


# ============================================================================
# Answer truncation (matches reference 56% implementation)
# ============================================================================

def truncate_answer(text, max_chars=120):
    """Truncate to first sentence or max_chars, whichever is shorter.

    This reduces noise for Lingo-Judge evaluation by removing rambling
    or repetitive model output. The reference implementation that achieved
    56% Lingo-Judge uses this same approach.
    """
    text = text.strip()
    if not text:
        return text

    # Find first sentence boundary
    for sep in ['. ', '.\n', '!\n', '?\n', '! ', '? ']:
        idx = text.find(sep)
        if idx != -1:
            text = text[:idx + 1]
            break

    # Hard limit
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(' ', 1)[0]

    return text.strip()


# ============================================================================
# Lingo-Judge evaluation
# ============================================================================

class LingoJudge:
    """Lingo-Judge evaluator — matches official LingoQA benchmark implementation.

    Reference: https://github.com/wayveai/LingoQA/blob/main/benchmark/judge.py

    Input format:
        [CLS]
        Question: {question}
        Answer: {reference_answer}
        Student: {model_prediction}

    Preprocessing: answers/predictions lowercased and stripped (questions kept as-is)
    Threshold: logit > 0.0 (equivalent to sigmoid > 0.5)
    Multi-reference: max logit across all reference answers
    """

    def __init__(self, model_name="wayveai/Lingo-Judge", device="cuda:0"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval().to(device)

    @staticmethod
    def preprocess(text):
        """Lowercase and strip — matches official implementation exactly."""
        return str(text).lower().strip()

    def score_single(self, question, references, prediction):
        """Score one prediction against multiple references.

        Returns max logit across references (Equation 1, LingoQA paper).
        """
        prediction = self.preprocess(prediction)
        # Question is NOT preprocessed (matches official code)
        texts = [
            f"{self.tokenizer.cls_token}\nQuestion: {question}\n"
            f"Answer: {self.preprocess(ref)}\nStudent: {prediction}"
            for ref in references
        ]

        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=128
        ).to(self.device)

        with self.torch.no_grad():
            logits = self.model(**inputs).logits.squeeze(-1)

        max_logit = logits.max().item()
        return max_logit

    def evaluate_batch(self, questions, references_list, predictions):
        """Evaluate a list of predictions. Returns accuracy and per-question scores."""
        scores = []
        for q, refs, pred in zip(questions, references_list, predictions):
            score = self.score_single(q, refs, pred)
            scores.append(score)

        scores = np.array(scores)
        correct = (scores > 0.0).sum()
        total = len(scores)
        accuracy = correct / total if total > 0 else 0.0

        return {
            "lingo_judge_accuracy": float(accuracy),
            "lingo_judge_correct": int(correct),
            "lingo_judge_total": total,
            "lingo_judge_mean_score": float(scores.mean()),
        }


def extract_question_from_prompt(human_msg):
    """Extract the raw question from a human turn, handling both video and image formats."""
    question = human_msg
    for tag in ["<image>", "<video>", "[VQA]"]:
        question = question.replace(tag, "")
    return question.strip()


def compute_lingo_judge_from_predictions(predictions_jsonl, val_data_path, judge,
                                          use_truncation=True):
    """Compute Lingo-Judge accuracy from LLaMA-Factory prediction JSONL.

    Since the val set has ground truth answers (not multi-reference like test set),
    we use the single ground truth as the reference for Lingo-Judge scoring.

    Args:
        predictions_jsonl: Path to generated_predictions.jsonl
            Each line: {"label": "...", "predict": "..."}
        val_data_path: Path to vqa_val.json (to extract questions)
        judge: LingoJudge instance
        use_truncation: Whether to apply answer truncation before scoring

    Returns:
        dict with Lingo-Judge accuracy and stats
    """
    # Load predictions
    preds = []
    labels = []
    with open(predictions_jsonl) as f:
        for line in f:
            data = json.loads(line)
            pred = data.get("predict", "")
            if use_truncation:
                pred = truncate_answer(pred)
            preds.append(pred)
            labels.append(data.get("label", ""))

    # Extract questions from val data
    with open(val_data_path) as f:
        val_data = json.load(f)

    # Sanity check
    n_preds = len(preds)
    n_val = len(val_data)
    if n_preds != n_val:
        print(f"WARNING: {n_preds} predictions vs {n_val} val samples. Using min({n_preds}, {n_val}).")
        n = min(n_preds, n_val)
    else:
        n = n_preds

    questions = []
    references_list = []
    predictions = []

    for i in range(n):
        # Find the human turn (may be after system turn in video format)
        human_msg = None
        for turn in val_data[i]["conversations"]:
            if turn["from"] == "human":
                human_msg = turn["value"]
                break
        if human_msg is None:
            human_msg = val_data[i]["conversations"][0]["value"]

        question = extract_question_from_prompt(human_msg)
        questions.append(question)
        references_list.append([labels[i]])
        predictions.append(preds[i])

    return judge.evaluate_batch(questions, references_list, predictions)


def compute_lingo_judge_on_test(predictions_jsonl, test_data_path, test_refs_path, judge,
                                 use_truncation=True):
    """Compute Lingo-Judge accuracy on the 500-question test set.

    This mirrors the official LingoQA benchmark evaluation.
    """
    # Load predictions
    pred_list = []
    with open(predictions_jsonl) as f:
        for line in f:
            data = json.loads(line)
            pred = data.get("predict", "")
            if use_truncation:
                pred = truncate_answer(pred)
            pred_list.append(pred)

    # Load test data
    with open(test_data_path) as f:
        test_data = json.load(f)

    # Load references
    with open(test_refs_path) as f:
        refs_data = json.load(f)

    ref_map = {}
    for item in refs_data:
        key = (item["question_id"], item["segment_id"])
        ref_map[key] = {
            "question": item["question"],
            "references": item["references"],
        }

    # Match predictions to references
    questions = []
    references_list = []
    predictions = []
    matched = 0

    for i, sample in enumerate(test_data):
        if i >= len(pred_list):
            break
        qid = sample.get("question_id", "")
        sid = sample.get("segment_id", "")
        key = (qid, sid)

        if key in ref_map:
            ref = ref_map[key]
            questions.append(ref["question"])
            references_list.append(ref["references"])
            predictions.append(pred_list[i])
            matched += 1

    print(f"  Test: matched {matched}/{len(test_data)} predictions to references")

    if matched == 0:
        return {"lingo_judge_accuracy": 0.0, "lingo_judge_total": 0, "warning": "no matches"}

    result = judge.evaluate_batch(questions, references_list, predictions)
    result["test_matched"] = matched
    return result


def run_official_benchmark(predictions_jsonl, test_data_path, output_csv_path,
                            use_truncation=True):
    """Export predictions in official LingoQA CSV format and run their benchmark."""
    import csv

    with open(test_data_path) as f:
        test_data = json.load(f)

    pred_list = []
    with open(predictions_jsonl) as f:
        for line in f:
            data = json.loads(line)
            pred = data.get("predict", "")
            if use_truncation:
                pred = truncate_answer(pred)
            pred_list.append(pred)

    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)
    with open(output_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "segment_id", "answer"])
        for i, sample in enumerate(test_data):
            if i >= len(pred_list):
                break
            writer.writerow([
                sample.get("question_id", ""),
                sample.get("segment_id", ""),
                pred_list[i],
            ])

    print(f"  Exported {min(len(pred_list), len(test_data))} predictions to {output_csv_path}")

    official_script = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "evaluation", "lingoqa_benchmark", "evaluate.py"
    )
    if os.path.exists(official_script):
        print(f"  Running official LingoQA benchmark...")
        result = subprocess.run(
            ["python", official_script, "--predictions_path", output_csv_path],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            for line in result.stdout.split("\n"):
                if "benchmark score" in line.lower():
                    print(f"  Official: {line.strip()}")
                    return line.strip()
        else:
            print(f"  Official benchmark failed: {result.stderr[:200]}")
    else:
        print(f"  Official benchmark script not found at {official_script}")
        print(f"  Run manually: python benchmark/evaluate.py --predictions_path {output_csv_path}")

    return None


# ============================================================================
# LLaMA-Factory helpers
# ============================================================================

def detect_video_format(config):
    """Detect if the config uses video format based on dataset name."""
    dataset_name = config.get("dataset", "")
    return "video" in dataset_name


def compute_total_steps(config):
    """Calculate total training steps from config and dataset size."""
    dataset_dir = config.get("dataset_dir", "data")
    dataset_name = config.get("dataset", "")

    with open(os.path.join(dataset_dir, "dataset_info.json")) as f:
        info = json.load(f)

    if dataset_name not in info:
        return None

    data_path = os.path.join(dataset_dir, info[dataset_name]["file_name"])
    with open(data_path) as f:
        n_samples = len(json.load(f))

    batch = config.get("per_device_train_batch_size", 1)
    accum = config.get("gradient_accumulation_steps", 1)
    epochs = config.get("num_train_epochs", 3)
    return math.ceil(n_samples / (batch * accum)) * epochs


def write_temp_config(base_config, overrides, path):
    """Write a YAML config with overrides applied."""
    merged = {**base_config, **overrides}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(merged, f, default_flow_style=False)


def run_training_segment(config, target_step, output_dir, resume_from=None):
    """Train up to target_step using LLaMA-Factory."""
    overrides = {"max_steps": target_step, "eval_strategy": "no"}
    if resume_from:
        overrides["resume_from_checkpoint"] = resume_from

    temp_path = os.path.join(output_dir, "_temp_configs", f"train_to_{target_step}.yaml")
    write_temp_config(config, overrides, temp_path)

    print(f"\n{'='*60}")
    print(f"TRAIN | target_step={target_step} | resume={'yes' if resume_from else 'no'}")
    print(f"{'='*60}")

    result = subprocess.run(["llamafactory-cli", "train", temp_path])
    return result.returncode == 0


def run_inference(config, checkpoint_path, output_dir, step, dataset_key="eval_dataset"):
    """Generate predictions on a dataset using a checkpoint.

    Automatically carries over video/image config parameters.
    """
    is_video = detect_video_format(config)

    pred_config = {
        "stage": "sft",
        "do_predict": True,
        "predict_with_generate": True,
        "model_name_or_path": config["model_name_or_path"],
        "adapter_name_or_path": checkpoint_path,
        "template": config["template"],
        "finetuning_type": "lora",
        "dataset_dir": config.get("dataset_dir", "data"),
        "eval_dataset": config.get(dataset_key, config.get("eval_dataset", "")),
        "cutoff_len": config.get("cutoff_len", 2048),
        "max_new_tokens": 256,
        "preprocessing_num_workers": config.get("preprocessing_num_workers", 8),
        "output_dir": output_dir,
        "overwrite_output_dir": True,
        "per_device_eval_batch_size": config.get("per_device_eval_batch_size", 4),
        "bf16": True,
        "flash_attn": "auto",
    }

    # Carry over video config parameters
    if is_video:
        for key in ["video_max_pixels", "video_min_pixels", "video_fps", "video_maxlen"]:
            if key in config:
                pred_config[key] = config[key]
        # Carry over visual merger setting for correct adapter loading
        if "freeze_multi_modal_projector" in config:
            pred_config["freeze_multi_modal_projector"] = config["freeze_multi_modal_projector"]
    else:
        # Legacy image format
        if "image_max_pixels" in config:
            pred_config["image_max_pixels"] = config["image_max_pixels"]
        if "image_min_pixels" in config:
            pred_config["image_min_pixels"] = config["image_min_pixels"]

    # Carry over system prompt (for image format; video format has it in data)
    if not is_video and "default_system" in config:
        pred_config["default_system"] = config["default_system"]

    # Carry over quantization
    if "quantization_bit" in config:
        pred_config["quantization_bit"] = config["quantization_bit"]
        pred_config["quantization_method"] = config.get("quantization_method", "bitsandbytes")

    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, "predict_config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(pred_config, f, default_flow_style=False)

    print(f"\n{'='*60}")
    print(f"INFERENCE | step={step} | dataset={pred_config['eval_dataset']}")
    print(f"{'='*60}")

    result = subprocess.run(["llamafactory-cli", "train", config_path])
    pred_file = os.path.join(output_dir, "generated_predictions.jsonl")
    if result.returncode == 0 and os.path.exists(pred_file):
        return pred_file
    print(f"ERROR: Inference failed at step {step}")
    return None


# ============================================================================
# Main orchestrator
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train VQA model with Lingo-Judge evaluation at each checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="LLaMA-Factory experiment YAML")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience (default: 5 evals without improvement)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint, skip already-evaluated steps")
    parser.add_argument("--val-data", type=str, default=None,
                        help="Path to validation data JSON (auto-detected from config if not set)")
    parser.add_argument("--test-data", type=str, default=None,
                        help="Path to test data JSON (auto-detected from config if not set)")
    parser.add_argument("--test-refs", type=str, default=None,
                        help="Path to test references JSON (auto-detected from config if not set)")
    parser.add_argument("--run-official-benchmark", action="store_true",
                        help="Also run official LingoQA benchmark on test set at each eval")
    parser.add_argument("--eval-val-subset", type=int, default=2000,
                        help="Number of val samples to evaluate (default: 2000, use -1 for all)")
    parser.add_argument("--no-truncation", action="store_true",
                        help="Disable answer truncation before Lingo-Judge scoring")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device for Lingo-Judge model")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    is_video = detect_video_format(config)
    use_truncation = not args.no_truncation

    # Auto-detect data paths based on format
    if is_video:
        prefix = "vqa_video_"
        media_key = "videos"
    else:
        prefix = "vqa_"
        media_key = "images"

    val_data_path = args.val_data or f"data/processed/{prefix}val.json"
    test_data_path = args.test_data or f"data/processed/{prefix}test.json"
    test_refs_path = args.test_refs or f"data/processed/{prefix}test_refs.json"

    eval_steps = config.get("eval_steps", 200)
    output_dir = config["output_dir"]
    config["save_steps"] = eval_steps

    total_steps = compute_total_steps(config)
    if total_steps is None:
        print("ERROR: Could not determine total steps")
        sys.exit(1)

    print(f"\n{'#'*60}")
    print(f"# VQA Training with Lingo-Judge Evaluation")
    print(f"{'#'*60}")
    print(f"Config:      {args.config}")
    print(f"Model:       {config['model_name_or_path']}")
    print(f"Format:      {'video (<video> + temporal tokens)' if is_video else 'image (5x <image>)'}")
    print(f"Truncation:  {'yes (first sentence / 120 chars)' if use_truncation else 'no'}")
    print(f"Total steps: {total_steps}")
    print(f"Eval every:  {eval_steps} steps")
    print(f"Patience:    {args.patience} evals")
    print(f"Output:      {output_dir}")
    print(f"Val subset:  {args.eval_val_subset if args.eval_val_subset > 0 else 'ALL'}")
    print(f"Official:    {'yes' if args.run_official_benchmark else 'no'}")
    if is_video:
        print(f"Video cfg:   max_px={config.get('video_max_pixels', 'default')}, "
              f"fps={config.get('video_fps', 'default')}, "
              f"maxlen={config.get('video_maxlen', 'default')}")
        print(f"Merger:      {'trainable' if not config.get('freeze_multi_modal_projector', True) else 'frozen'}")
    print(f"{'#'*60}\n")

    # --- Build val subset for faster evaluation ---
    dataset_dir = config.get("dataset_dir", "data")
    ds_info_path = os.path.join(dataset_dir, "dataset_info.json")
    val_subset_path = val_data_path
    val_eval_dataset_name = config.get("eval_dataset", f"{prefix}val")

    # Determine the subset dataset name for video vs image format
    val_subset_ds_name = f"{prefix}val_subset"

    if args.eval_val_subset > 0:
        with open(val_data_path) as f:
            val_full = json.load(f)
        if len(val_full) > args.eval_val_subset:
            # Deterministic subset
            rng = np.random.RandomState(42)
            indices = rng.choice(len(val_full), size=args.eval_val_subset, replace=False)
            val_subset = [val_full[i] for i in sorted(indices)]

            val_subset_filename = f"{prefix}val_subset.json"
            val_subset_path = os.path.join(dataset_dir, "processed", val_subset_filename)
            with open(val_subset_path, "w") as f:
                json.dump(val_subset, f)

            # Register in dataset_info.json
            with open(ds_info_path) as f:
                ds_info = json.load(f)

            if val_subset_ds_name not in ds_info:
                ds_entry = {
                    "file_name": f"processed/{val_subset_filename}",
                    "formatting": "sharegpt",
                    "columns": {"messages": "conversations", media_key: media_key},
                    "tags": {
                        "role_tag": "from",
                        "content_tag": "value",
                        "user_tag": "human",
                        "assistant_tag": "gpt",
                    },
                }
                if is_video:
                    ds_entry["tags"]["system_tag"] = "system"
                ds_info[val_subset_ds_name] = ds_entry
                with open(ds_info_path, "w") as f:
                    json.dump(ds_info, f, indent=2)

            val_eval_dataset_name = val_subset_ds_name
            print(f"Created val subset: {args.eval_val_subset}/{len(val_full)} samples")
        else:
            print(f"Val set ({len(val_full)}) <= subset size ({args.eval_val_subset}), using full val")

    # Register test dataset if needed
    test_ds_name = f"{prefix}test"
    if args.run_official_benchmark and os.path.exists(test_data_path):
        with open(ds_info_path) as f:
            ds_info = json.load(f)
        if test_ds_name not in ds_info:
            ds_entry = {
                "file_name": os.path.relpath(test_data_path, dataset_dir),
                "formatting": "sharegpt",
                "columns": {"messages": "conversations", media_key: media_key},
                "tags": {
                    "role_tag": "from",
                    "content_tag": "value",
                    "user_tag": "human",
                    "assistant_tag": "gpt",
                },
            }
            if is_video:
                ds_entry["tags"]["system_tag"] = "system"
            ds_info[test_ds_name] = ds_entry
            with open(ds_info_path, "w") as f:
                json.dump(ds_info, f, indent=2)
            print(f"Registered {test_ds_name} in dataset_info.json")

    # --- Load Lingo-Judge once ---
    print("Loading Lingo-Judge model...")
    judge = LingoJudge(device=args.device)
    print("Lingo-Judge loaded.\n")

    # --- State ---
    metrics_log = []
    metrics_path = os.path.join(output_dir, "task_metrics_log.json")
    best_accuracy = 0.0
    best_step = 0
    no_improve = 0
    start_step = 0

    # Resume
    if args.resume and os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics_log = json.load(f)
        if metrics_log:
            start_step = metrics_log[-1]["step"]
            best_entry = max(metrics_log, key=lambda x: x["primary_metric"])
            best_accuracy = best_entry["primary_metric"]
            best_step = best_entry["step"]
            print(f"Resuming from step {start_step}, best Lingo-Judge={best_accuracy:.4f} @ step {best_step}\n")

    # Build eval schedule
    eval_points = sorted(set(
        list(range(eval_steps, total_steps + 1, eval_steps)) +
        ([total_steps] if total_steps % eval_steps != 0 else [])
    ))
    eval_points = [s for s in eval_points if s > start_step]
    current_step = start_step

    for target_step in eval_points:
        # Resume checkpoint
        resume_ckpt = None
        if current_step > 0:
            ckpt = os.path.join(output_dir, f"checkpoint-{current_step}")
            if os.path.exists(ckpt):
                resume_ckpt = ckpt

        # === TRAIN ===
        t0 = time.time()
        ok = run_training_segment(config, target_step, output_dir, resume_ckpt)
        train_min = (time.time() - t0) / 60
        if not ok:
            print(f"\nERROR: Training failed at step {target_step}")
            break

        # Find checkpoint
        ckpt = os.path.join(output_dir, f"checkpoint-{target_step}")
        if not os.path.exists(ckpt):
            for d in sorted(os.listdir(output_dir), reverse=True):
                if d.startswith("checkpoint-"):
                    ckpt = os.path.join(output_dir, d)
                    target_step = int(d.split("-")[1])
                    break

        # === INFERENCE on val subset ===
        pred_dir = os.path.join(output_dir, f"predictions_step{target_step}")

        val_eval_config = dict(config)
        val_eval_config["eval_dataset"] = val_eval_dataset_name

        t0 = time.time()
        pred_file = run_inference(val_eval_config, ckpt, pred_dir, target_step)
        pred_min = (time.time() - t0) / 60

        if pred_file is None:
            current_step = target_step
            continue

        # === EVALUATE with Lingo-Judge on val ===
        print(f"\nEvaluating with Lingo-Judge on val subset...")
        val_metrics = compute_lingo_judge_from_predictions(
            pred_file, val_subset_path, judge, use_truncation=use_truncation
        )

        # === BUILD METRICS ENTRY ===
        metrics = {
            "primary_metric": val_metrics["lingo_judge_accuracy"],
            "primary_metric_name": "Lingo-Judge",
            "val_lingo_judge_accuracy": val_metrics["lingo_judge_accuracy"],
            "val_lingo_judge_correct": val_metrics["lingo_judge_correct"],
            "val_lingo_judge_total": val_metrics["lingo_judge_total"],
            "val_lingo_judge_mean_score": val_metrics["lingo_judge_mean_score"],
            "step": target_step,
            "train_min": round(train_min, 1),
            "pred_min": round(pred_min, 1),
        }
        metrics_log.append(metrics)

        os.makedirs(output_dir, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(metrics_log, f, indent=2)

        # === PRINT ===
        accuracy = val_metrics["lingo_judge_accuracy"]
        print(f"\n{'='*60}")
        print(f"Step {target_step}/{total_steps} | Val Lingo-Judge: {accuracy:.4f} "
              f"({val_metrics['lingo_judge_correct']}/{val_metrics['lingo_judge_total']})")
        print(f"Time: train={train_min:.1f}min | inference={pred_min:.1f}min")

        # === EARLY STOPPING (based on val accuracy) ===
        if accuracy > best_accuracy:
            delta = accuracy - best_accuracy
            best_accuracy = accuracy
            best_step = target_step
            no_improve = 0
            print(f">>> New best Lingo-Judge! (+{delta:.4f})")
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{args.patience})")

        print(f"Best: Lingo-Judge={best_accuracy:.4f} @ step {best_step}")
        print(f"{'='*60}")

        if no_improve >= args.patience:
            print(f"\n*** EARLY STOPPING at step {target_step} ***")
            print(f"Best Lingo-Judge: {best_accuracy:.4f} @ step {best_step}")
            break

        current_step = target_step

    # === FINAL TEST EVALUATION (best checkpoint only) ===
    test_metrics = {}
    if args.run_official_benchmark and os.path.exists(test_data_path) and best_step > 0:
        best_ckpt = os.path.join(output_dir, f"checkpoint-{best_step}")
        if os.path.exists(best_ckpt):
            print(f"\n{'='*60}")
            print(f"FINAL TEST EVALUATION | Best checkpoint: step {best_step}")
            print(f"{'='*60}")

            test_pred_dir = os.path.join(output_dir, f"test_predictions_best_step{best_step}")
            test_eval_config = dict(config)
            test_eval_config["eval_dataset"] = test_ds_name

            test_pred_file = run_inference(test_eval_config, best_ckpt, test_pred_dir, best_step)
            if test_pred_file:
                print("Evaluating with Lingo-Judge on test set...")
                test_metrics = compute_lingo_judge_on_test(
                    test_pred_file, test_data_path, test_refs_path, judge,
                    use_truncation=use_truncation
                )

                csv_path = os.path.join(test_pred_dir, "predictions.csv")
                official_result = run_official_benchmark(
                    test_pred_file, test_data_path, csv_path,
                    use_truncation=use_truncation
                )

                test_acc = test_metrics.get("lingo_judge_accuracy", 0)
                print(f"\nTest Lingo-Judge: {test_acc:.4f} "
                      f"({test_metrics.get('lingo_judge_correct', 0)}/{test_metrics.get('lingo_judge_total', 0)})")
                if official_result:
                    print(f"Official benchmark: {official_result}")

                test_metrics_path = os.path.join(output_dir, "test_metrics.json")
                with open(test_metrics_path, "w") as f:
                    json.dump(test_metrics, f, indent=2)
                print(f"Test metrics saved to {test_metrics_path}")

    # === SUMMARY ===
    print(f"\n{'#'*60}")
    print(f"# TRAINING COMPLETE")
    print(f"{'#'*60}")
    if metrics_log:
        print(f"Best Val Lingo-Judge: {best_accuracy:.4f} @ step {best_step}")
        print(f"Checkpoint: {os.path.join(output_dir, f'checkpoint-{best_step}')}")
        print(f"\nStep  | Val LJ | Val Correct")
        print(f"------+--------+------------")
        for m in metrics_log:
            print(f"{m['step']:5d} | {m['val_lingo_judge_accuracy']:.4f} | "
                  f"{m['val_lingo_judge_correct']:3d}/{m['val_lingo_judge_total']:4d}")
        if test_metrics:
            print(f"\nFinal Test Lingo-Judge (step {best_step}): "
                  f"{test_metrics.get('lingo_judge_accuracy', 0):.4f} "
                  f"({test_metrics.get('lingo_judge_correct', 0)}/{test_metrics.get('lingo_judge_total', 0)})")
    print(f"\nMetrics: {metrics_path}")
    print(f"\nSOTA comparison: 60.8% (LingoQA baseline) | Human: 96.6%")


if __name__ == "__main__":
    main()
