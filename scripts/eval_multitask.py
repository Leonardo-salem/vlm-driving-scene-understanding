#!/usr/bin/env python3
"""Evaluate a multi-task checkpoint on all three driving benchmarks.

Loads base model + LoRA adapter, generates predictions for each task,
and computes metrics using the existing evaluation modules.

Tasks:
  - Grounding (Talk2Car): AP50 via evaluation/eval_grounding.py
  - VQA (LingoQA): Lingo-Judge via evaluation/eval_vqa.py
  - Trajectory (CoVLA-Mini): ADE/FDE via evaluation/eval_trajectory.py

Example:
    python scripts/eval_multitask.py \
        --model_family qwen2.5-vl \
        --model_name Qwen/Qwen2.5-VL-3B-Instruct \
        --checkpoint results/checkpoints/qwen2.5-3b-multitask/checkpoint-5000 \
        --output_dir results/metrics/multitask \
        --tasks grounding vqa trajectory
"""

import argparse
import importlib
import json
import logging
import os
import sys

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig

# Add project root to path for evaluation imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluation.eval_grounding import evaluate_grounding
from evaluation.eval_trajectory import evaluate_trajectory
from evaluation.eval_vqa import LingoJudge

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "qwen2.5-vl": {
        "class_name": "Qwen2_5_VLForConditionalGeneration",
    },
    "qwen3-vl": {
        "class_name": "Qwen3VLForConditionalGeneration",
    },
}

VQA_SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)

# Single-task baselines for comparison
BASELINES = {
    "grounding": {"AP50": 0.7352},
    "vqa": {"lingo_judge_accuracy": 0.544},
    "trajectory": {"ADE_3s": 0.58, "FDE_3s": 1.27},
}
# ─── Model Loading ──────────────────────────────────────────────────────

def load_model(model_family, model_name, checkpoint_path):
    """Load base model with 4-bit QLoRA quantization + LoRA adapter.

    Uses the same 4-bit NF4 quantization as training to ensure LoRA
    adapters produce correct outputs. See TRAJECTORY_DEBUG_REPORT.md.
    """
    reg = MODEL_REGISTRY[model_family]
    model_cls = getattr(importlib.import_module("transformers"), reg["class_name"])

    logger.info(f"Loading base model {model_name} (4-bit QLoRA)...")
    model = model_cls.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )

    logger.info(f"Loading LoRA adapter from {checkpoint_path}...")
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.eval()
    return model
# ─── Grounding Evaluation ───────────────────────────────────────────────

def eval_grounding(model, processor, data_path, images_base, min_pixels,
                   max_pixels, max_samples, max_new_tokens=64):
    """Generate grounding predictions and compute AP50."""
    logger.info(f"Loading grounding data from {data_path}...")
    with open(data_path) as f:
        samples = json.load(f)

    if max_samples and max_samples < len(samples):
        samples = samples[:max_samples]
    logger.info(f"Evaluating {len(samples)} grounding samples...")

    predictions = []
    for sample in tqdm(samples, desc="Grounding"):
        convs = sample["conversations"]
        human_text = convs[0]["value"].replace("<image>", "").strip()
        gt_text = convs[1]["value"]
        image_path = os.path.join(images_base, sample["images"][0])

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": f"file://{image_path}",
                 "min_pixels": min_pixels, "max_pixels": max_pixels},
                {"type": "text", "text": human_text},
            ]},
        ]

        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        img_inputs, _ = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=img_inputs or None,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        pred_text = processor.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        predictions.append({
            "id": sample.get("id", ""),
            "prediction": pred_text,
            "ground_truth": gt_text,
        })

    metrics = evaluate_grounding(predictions)
    return predictions, metrics
# ─── VQA Evaluation ─────────────────────────────────────────────────────

def eval_vqa_lingojudge(model, processor, data_path, images_base, min_pixels,
                        max_pixels, max_samples, max_new_tokens=64):
    """Generate VQA predictions and compute Lingo-Judge accuracy.

    Uses the processed vqa_val.json (ShareGPT format) for generation,
    then runs Lingo-Judge on the results.
    """
    logger.info(f"Loading VQA data from {data_path}...")
    with open(data_path) as f:
        samples = json.load(f)

    if max_samples and max_samples < len(samples):
        samples = samples[:max_samples]
    logger.info(f"Evaluating {len(samples)} VQA samples...")

    # Load refs file if available (for test set where gpt field is empty)
    refs_path = data_path.replace(".json", "_refs.json")
    refs_by_qid = {}
    if os.path.exists(refs_path):
        with open(refs_path) as f:
            refs_data = json.load(f)
        for r in refs_data:
            refs_by_qid[r["question_id"]] = r["references"]
        logger.info(f"Loaded {len(refs_by_qid)} reference entries from {refs_path}")

    predictions = []
    for sample in tqdm(samples, desc="VQA"):
        convs = sample["conversations"]
        # Find human and gpt messages by role (handles optional system message)
        human_text, gt_text = "", ""
        for c in convs:
            if c["from"] == "human":
                human_text = c["value"].replace("<image>", "").replace("<video>", "").strip()
            elif c["from"] == "gpt":
                gt_text = c["value"]
        # Use refs file if available, otherwise fall back to gpt field
        qid = sample.get("question_id", sample.get("id", ""))
        references = refs_by_qid.get(qid, [gt_text] if gt_text else [""])
        # Handle both formats: videos=[[p1,p2,...]] (v2) vs images=[p1,p2,...] (v1)
        raw_paths = sample.get("videos", sample.get("images", []))
        if raw_paths and isinstance(raw_paths[0], list):
            raw_paths = raw_paths[0]  # unwrap nested list
        video_paths = [os.path.join(images_base, p) for p in raw_paths]

        messages = [
            {"role": "system", "content": [{"type": "text", "text": VQA_SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "video", "video": video_paths, "fps": 1.0,
                 "min_pixels": min_pixels, "max_pixels": max_pixels},
                {"type": "text", "text": human_text},
            ]},
        ]

        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        _, vid_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            videos=vid_inputs or None,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                no_repeat_ngram_size=3,
                repetition_penalty=1.1,
            )

        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        pred_text = processor.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        predictions.append({
            "id": sample.get("id", ""),
            "question": human_text,
            "prediction": pred_text,
            "ground_truth": gt_text,
            "references": references,
        })

    # Run Lingo-Judge
    logger.info("Running Lingo-Judge...")
    judge = LingoJudge(device="cuda:0")
    questions = [p["question"] for p in predictions]
    references_list = [p["references"] for p in predictions]
    pred_texts = [p["prediction"] for p in predictions]
    lj_results = judge.evaluate(questions, references_list, pred_texts)

    metrics = {
        "lingo_judge_accuracy": lj_results["lingo_judge_accuracy"],
        "lingo_judge_correct": lj_results["lingo_judge_correct"],
        "lingo_judge_total": lj_results["lingo_judge_total"],
        "total_samples": len(predictions),
    }
    return predictions, metrics
# ─── Trajectory Evaluation ──────────────────────────────────────────────

def eval_trajectory(model, processor, data_path, images_base, min_pixels,
                    max_pixels, max_samples, max_new_tokens=256):
    """Generate trajectory predictions and compute ADE/FDE."""
    logger.info(f"Loading trajectory data from {data_path}...")
    with open(data_path) as f:
        samples = json.load(f)

    if max_samples and max_samples < len(samples):
        samples = samples[:max_samples]
    logger.info(f"Evaluating {len(samples)} trajectory samples...")

    predictions = []
    for sample in tqdm(samples, desc="Trajectory"):
        convs = sample["conversations"]
        human_text = convs[0]["value"].replace("<image>", "").strip()
        gt_text = convs[1]["value"]
        image_path = os.path.join(images_base, sample["images"][0])

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": f"file://{image_path}",
                 "min_pixels": min_pixels, "max_pixels": max_pixels},
                {"type": "text", "text": human_text},
            ]},
        ]

        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        img_inputs, _ = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=img_inputs or None,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        pred_text = processor.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        predictions.append({
            "id": sample.get("id", ""),
            "prediction": pred_text,
            "ground_truth": gt_text,
        })

    metrics = evaluate_trajectory(predictions)
    return predictions, metrics
# ─── Summary ─────────────────────────────────────────────────────────────

def print_summary(all_metrics, checkpoint_path, model_name):
    """Print formatted summary with baseline comparisons."""
    print("\n" + "=" * 60)
    print("  Multi-Task Evaluation Results")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Model:      {model_name}")

    if "grounding" in all_metrics:
        m = all_metrics["grounding"]
        b = BASELINES["grounding"]
        ap50 = m.get("AP50", 0)
        delta = ap50 - b["AP50"]
        print(f"\n--- Grounding (Talk2Car, {m.get('total_samples', '?')} samples) ---")
        print(f"  AP50:              {ap50:.4f} ({ap50 * 100:.2f}%)")
        print(f"  Single-task:       {b['AP50']:.4f} ({b['AP50'] * 100:.2f}%)")
        print(f"  Delta:             {delta:+.4f} ({delta * 100:+.2f}pp)")
        print(f"  Parse rate:        {m.get('parse_success_rate', 0):.1%}")

    if "vqa" in all_metrics:
        m = all_metrics["vqa"]
        b = BASELINES["vqa"]
        acc = m.get("lingo_judge_accuracy", 0)
        delta = acc - b["lingo_judge_accuracy"]
        print(f"\n--- VQA (LingoQA, {m.get('total_samples', '?')} samples) ---")
        print(f"  Lingo-Judge:       {acc:.4f} ({acc * 100:.2f}%)")
        print(f"  Single-task:       {b['lingo_judge_accuracy']:.4f} ({b['lingo_judge_accuracy'] * 100:.2f}%)")
        print(f"  Delta:             {delta:+.4f} ({delta * 100:+.2f}pp)")

    if "trajectory" in all_metrics:
        m = all_metrics["trajectory"]
        b = BASELINES["trajectory"]
        ade = m.get("ADE_3s", float("inf"))
        fde = m.get("FDE_3s", float("inf"))
        print(f"\n--- Trajectory (CoVLA-Mini, {m.get('total_samples', '?')} samples) ---")
        print(f"  ADE@3s:            {ade:.4f} m")
        print(f"  FDE@3s:            {fde:.4f} m")
        print(f"  Single-task:       ADE={b['ADE_3s']:.2f}m, FDE={b['FDE_3s']:.2f}m")
        print(f"  Delta:             ADE {ade - b['ADE_3s']:+.4f}m, FDE {fde - b['FDE_3s']:+.4f}m")
        print(f"  Parse rate:        {m.get('parse_success_rate', 0):.1%}")

    print("=" * 60)
# ─── Main ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate multi-task checkpoint on all driving benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_family", default="qwen2.5-vl",
                    choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--checkpoint", required=True,
                    help="Path to LoRA checkpoint directory")
    p.add_argument("--output_dir", default="results/metrics/multitask")
    p.add_argument("--tasks", nargs="+",
                    default=["grounding", "vqa", "trajectory"],
                    choices=["grounding", "vqa", "trajectory"],
                    help="Tasks to evaluate")
    p.add_argument("--grounding_data",
                    default="data/processed/grounding_test.json")
    p.add_argument("--vqa_data",
                    default="data/processed/vqa_test.json")
    p.add_argument("--trajectory_data",
                    default="data/processed/trajectory_val.json")
    p.add_argument("--images_base", default="data/",
                    help="Base directory for image paths")
    p.add_argument("--max_samples", type=int, default=0,
                    help="Max samples per task (0 = all)")
    p.add_argument("--trajectory_max_samples", type=int, default=500,
                    help="Max samples for trajectory eval (0 = all)")
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=401408)
    return p.parse_args()
def main():
    args = parse_args()
    max_samples = args.max_samples if args.max_samples > 0 else None

    # Load model once, reuse for all tasks
    model = load_model(args.model_family, args.model_name, args.checkpoint)
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_name = os.path.basename(args.checkpoint)
    all_metrics = {}

    # Evaluate each task
    if "grounding" in args.tasks:
        preds, metrics = eval_grounding(
            model, processor, args.grounding_data, args.images_base,
            args.min_pixels, args.max_pixels, max_samples,
        )
        all_metrics["grounding"] = metrics
        pred_path = os.path.join(args.output_dir, f"{checkpoint_name}_grounding_preds.json")
        with open(pred_path, "w") as f:
            json.dump(preds, f, indent=2)
        logger.info(f"Grounding AP50: {metrics.get('AP50', 0):.4f}")

    if "vqa" in args.tasks:
        preds, metrics = eval_vqa_lingojudge(
            model, processor, args.vqa_data, args.images_base,
            args.min_pixels, args.max_pixels, max_samples,
        )
        all_metrics["vqa"] = metrics
        pred_path = os.path.join(args.output_dir, f"{checkpoint_name}_vqa_preds.json")
        with open(pred_path, "w") as f:
            json.dump(preds, f, indent=2)
        logger.info(f"VQA Lingo-Judge: {metrics.get('lingo_judge_accuracy', 0):.4f}")

    if "trajectory" in args.tasks:
        traj_max = args.trajectory_max_samples if args.trajectory_max_samples > 0 else None
        preds, metrics = eval_trajectory(
            model, processor, args.trajectory_data, args.images_base,
            args.min_pixels, args.max_pixels, traj_max,
        )
        all_metrics["trajectory"] = metrics
        pred_path = os.path.join(args.output_dir, f"{checkpoint_name}_trajectory_preds.json")
        with open(pred_path, "w") as f:
            json.dump(preds, f, indent=2)
        logger.info(f"Trajectory ADE@3s: {metrics.get('ADE_3s', float('inf')):.4f}")

    # Save combined metrics
    metrics_path = os.path.join(args.output_dir, f"{checkpoint_name}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"All metrics saved to {metrics_path}")

    # Print summary
    print_summary(all_metrics, args.checkpoint, args.model_name)
if __name__ == "__main__":
    main()
