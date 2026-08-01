#!/usr/bin/env python3
"""Benchmark inference latency for the unified multitask model (Qwen2.5-VL-3B)."""

import argparse, importlib, json, logging, os, time
import numpy as np
import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

PROJECT = "."
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_CLASS_NAME = "Qwen2_5_VLForConditionalGeneration"
CHECKPOINT = "results/checkpoints/qwen2.5-3b-multitask/checkpoint-1600"

TASK_CONFIGS = {
    "grounding": {"data_path": "data/processed/grounding_test.json", "max_new_tokens": 64, "input_type": "image", "system_prompt": None},
    "vqa": {"data_path": "data/processed/vqa_val.json", "max_new_tokens": 64, "input_type": "video",
            "system_prompt": "You are a helpful driving assistant. Answer the question based on the video frames from the vehicle's front camera."},
    "trajectory": {"data_path": "data/processed/trajectory_val.json", "max_new_tokens": 256, "input_type": "image", "system_prompt": None},
}

def load_model(checkpoint_path):
    model_cls = getattr(importlib.import_module("transformers"), MODEL_CLASS_NAME)
    logger.info(f"Loading {MODEL_NAME} (bf16 + merge)...")
    model = model_cls.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto")
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model = model.merge_and_unload()
    model.eval()
    return model

def load_samples(data_path, num_samples):
    with open(os.path.join(PROJECT, data_path)) as f:
        data = json.load(f)[:num_samples]
    samples = []
    for item in data:
        convs = item["conversations"]
        human_text = convs[0]["value"].replace("<image>", "").replace("<image>\n", "").strip()
        samples.append({"human_text": human_text, "image_paths": [os.path.join(PROJECT, "data/", p) for p in item["images"]]})
    return samples

def run_single(model, processor, sample, task_config):
    messages = []
    if task_config["system_prompt"]:
        messages.append({"role": "system", "content": [{"type": "text", "text": task_config["system_prompt"]}]})
    user_content = []
    if task_config["input_type"] == "video":
        user_content.append({"type": "video", "video": sample["image_paths"], "fps": 1.0, "min_pixels": 200704, "max_pixels": 401408})
    else:
        user_content.append({"type": "image", "image": f"file://{sample['image_paths'][0]}", "min_pixels": 200704, "max_pixels": 401408})
    user_content.append({"type": "text", "text": sample["human_text"]})
    messages.append({"role": "user", "content": user_content})

    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if task_config["input_type"] == "video":
        img_inputs, vid_inputs = None, process_vision_info(messages)[1]
    else:
        img_inputs, vid_inputs = process_vision_info(messages)[0], None

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    inputs = processor(text=[text], images=img_inputs or None, videos=vid_inputs or None, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=task_config["max_new_tokens"], do_sample=False)
    gen_ids = out[0, inputs["input_ids"].shape[1]:]
    processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, len(gen_ids)

def benchmark_task(model, processor, task_name, task_config, num_samples, warmup):
    samples = load_samples(task_config["data_path"], num_samples + warmup)
    logger.info(f"\n  Benchmarking: {task_name.upper()} | Warmup: {warmup} | Measured: {num_samples}")
    latencies, tokens = [], []
    for i, sample in enumerate(samples):
        lat, ntok = run_single(model, processor, sample, task_config)
        if i < warmup:
            logger.info(f"  [warmup {i+1}/{warmup}] {lat:.3f}s ({ntok} tokens)")
        else:
            latencies.append(lat); tokens.append(ntok)
            idx = i - warmup + 1
            if idx <= 3 or idx == num_samples:
                logger.info(f"  [sample {idx}/{num_samples}] {lat:.3f}s ({ntok} tokens)")
    latencies, tokens = np.array(latencies), np.array(tokens)
    stats = {"task": task_name, "latency_mean_s": float(np.mean(latencies)), "latency_std_s": float(np.std(latencies)),
             "latency_median_s": float(np.median(latencies)), "latency_min_s": float(np.min(latencies)),
             "latency_max_s": float(np.max(latencies)), "tokens_mean": float(np.mean(tokens)),
             "tokens_std": float(np.std(tokens)), "num_samples": len(latencies)}
    logger.info(f"  Mean: {stats['latency_mean_s']:.3f}s +/- {stats['latency_std_s']:.3f}s | Median: {stats['latency_median_s']:.3f}s | Tokens: {stats['tokens_mean']:.1f}")
    return stats

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--tasks", nargs="+", default=["grounding", "vqa", "trajectory"], choices=["grounding", "vqa", "trajectory"])
    args = p.parse_args()

    model = load_model(os.path.join(PROJECT, CHECKPOINT))
    processor = AutoProcessor.from_pretrained(MODEL_NAME, min_pixels=200704, max_pixels=401408)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9

    results = []
    for task in args.tasks:
        s = benchmark_task(model, processor, task, TASK_CONFIGS[task], args.num_samples, args.warmup)
        s.update({"model": MODEL_NAME, "checkpoint": CHECKPOINT, "gpu": gpu_name, "quantization": "bf16 (merged)"})
        results.append(s)

    out_dir = os.path.join(PROJECT, "results/metrics/latency")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "qwen2.5-3b_multitask_latency.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("  LATENCY — Qwen2.5-VL-3B Unified Multitask (checkpoint-1600)")
    print(f"  GPU: {gpu_name} ({gpu_mem:.0f} GB) | bf16 merged | ONE model, all tasks")
    print("=" * 70)
    print(f"  {'Task':<15} {'Mean (s)':<12} {'Std (s)':<10} {'Median (s)':<12} {'Tokens':<10}")
    print("-" * 70)
    for r in results:
        print(f"  {r['task']:<15} {r['latency_mean_s']:<12.3f} {r['latency_std_s']:<10.3f} {r['latency_median_s']:<12.3f} {r['tokens_mean']:<10.1f}")
    print("=" * 70)

if __name__ == "__main__":
    main()
