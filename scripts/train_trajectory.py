#!/usr/bin/env python3
"""Fine-tune VLMs on CoVLA trajectory prediction with QLoRA.

Single image + vehicle state → scene analysis + 6 trajectory waypoints.
Adapted from train_vqa.py with single-image input and JSON data format.

Example:
    python scripts/train_trajectory.py \
        --model_family qwen2.5-vl \
        --model_name Qwen/Qwen2.5-VL-3B-Instruct \
        --train_json data/processed/trajectory_train.json \
        --output_dir results/checkpoints/qwen2.5-3b-trajectory
"""

import argparse
import importlib
import json
import logging
import math
import os
import re

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "qwen2.5-vl": {
        "class_name": "Qwen2_5_VLForConditionalGeneration",
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "merger_targets": ["visual.merger.mlp.0", "visual.merger.mlp.2"],
    },
    "qwen3-vl": {
        "class_name": "Qwen3VLForConditionalGeneration",
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "merger_targets": ["visual.merger.linear_fc1", "visual.merger.linear_fc2"],
    },
}


# ─── Dataset ─────────────────────────────────────────────────────────────

class TrajectoryDataset(torch.utils.data.Dataset):
    """CoVLA trajectory dataset. Single image per sample, loaded from JSON."""

    def __init__(self, json_path, images_base, min_pixels, max_pixels):
        with open(json_path) as f:
            self.data = json.load(f)
        self.images_base = images_base
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        logger.info(f"Loaded {len(self.data)} trajectory samples from {json_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        convs = sample["conversations"]
        human_text = convs[0]["value"]
        gpt_text = convs[1]["value"]
        image_rel = sample["images"][0]
        image_path = os.path.join(self.images_base, image_rel)

        # Strip the <image>\n prefix — Qwen processor handles image tokens
        text_only = human_text.replace("<image>\n", "")

        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": f"file://{image_path}",
                            "min_pixels": self.min_pixels,
                            "max_pixels": self.max_pixels,
                        },
                        {"type": "text", "text": text_only},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": gpt_text}],
                },
            ]
        }


# ─── Collator ────────────────────────────────────────────────────────────

class TrajectoryCollator:
    """Processes single-image inputs and masks labels for assistant-only loss."""

    def __init__(self, processor):
        self.processor = processor
        tok = processor.tokenizer
        self.im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_id = tok.encode("assistant", add_special_tokens=False)[0]
        self.nl_id = tok.encode("\n", add_special_tokens=False)[0]

    def __call__(self, batch):
        texts, all_images = [], []
        for item in batch:
            text = self.processor.apply_chat_template(
                item["messages"], add_generation_prompt=False, tokenize=False
            )
            texts.append(text)
            img_inputs, _ = process_vision_info(item["messages"])
            if img_inputs:
                all_images.extend(img_inputs)

        inputs = self.processor(
            text=texts,
            images=all_images or None,
            padding=True,
            return_tensors="pt",
        )

        labels = inputs["input_ids"].clone()
        for b in range(labels.shape[0]):
            self._mask_labels(labels[b])
        inputs["labels"] = labels
        return inputs

    def _mask_labels(self, ids):
        """Only compute loss on assistant response tokens."""
        mask = torch.ones(len(ids), dtype=torch.bool)
        i = 0
        while i < len(ids) - 2:
            if (ids[i].item() == self.im_start_id
                    and ids[i + 1].item() == self.assistant_id
                    and ids[i + 2].item() == self.nl_id):
                start = i + 3
                end = len(ids)
                for j in range(start, len(ids)):
                    if ids[j].item() == self.im_end_id:
                        end = j + 1
                        break
                mask[start:end] = False
                i = end
            else:
                i += 1
        ids[mask] = -100


# ─── Callbacks ───────────────────────────────────────────────────────────

class MergerGradientCheck(TrainerCallback):

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if state.global_step != 0:
            return
        found = False
        for name, param in model.named_parameters():
            if "merger" in name and "lora" in name and param.grad is not None:
                logger.info(f"  Merger grad: {name} = {param.grad.norm():.6f}")
                found = True
        if found:
            logger.info("Merger LoRA gradients OK.")
        else:
            logger.warning("No merger LoRA gradients found!")


class EvalTrajectoryCallback(TrainerCallback):
    """Compute ADE/FDE on val samples after each checkpoint save."""

    def __init__(self, val_json, images_base, processor, min_pixels, max_pixels,
                 max_samples=50):
        with open(val_json) as f:
            data = json.load(f)
        self.samples = []
        for item in data[:max_samples]:
            convs = item["conversations"]
            self.samples.append({
                "human_text": convs[0]["value"],
                "gt_text": convs[1]["value"],
                "image_path": os.path.join(images_base, item["images"][0]),
            })
        self.processor = processor
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.results = []
        logger.info(f"EvalTrajectoryCallback: {len(self.samples)} samples loaded")

    @staticmethod
    def _parse_waypoints(text):
        matches = re.findall(
            r"t=[\d.]+s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)", text)
        if matches:
            return [(float(x), float(y)) for x, y in matches]
        matches = re.findall(
            r"\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)", text)
        if len(matches) >= 2:
            return [(float(x), float(y)) for x, y in matches]
        return None

    @staticmethod
    def _compute_ade(pred, gt):
        n = min(len(pred), len(gt))
        if n == 0:
            return float("inf")
        return sum(math.sqrt((pred[i][0] - gt[i][0])**2 + (pred[i][1] - gt[i][1])**2)
                   for i in range(n)) / n

    @staticmethod
    def _compute_fde(pred, gt):
        n = min(len(pred), len(gt))
        if n == 0:
            return float("inf")
        return math.sqrt((pred[n-1][0] - gt[n-1][0])**2 + (pred[n-1][1] - gt[n-1][1])**2)

    def on_save(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        logger.info(f"Running trajectory eval at step {state.global_step}...")
        model.eval()
        ades, fdes, parse_ok = [], [], 0

        for sample in self.samples:
            text_only = sample["human_text"].replace("<image>\n", "")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": f"file://{sample['image_path']}",
                 "min_pixels": self.min_pixels, "max_pixels": self.max_pixels},
                {"type": "text", "text": text_only},
            ]}]
            text = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            img_inputs, _ = process_vision_info(messages)
            inputs = self.processor(
                text=[text], images=img_inputs, return_tensors="pt", padding=True
            ).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=512,
                    do_sample=False, temperature=None, top_p=None)
            pred_text = self.processor.batch_decode(
                out[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)[0]

            pred_wp = self._parse_waypoints(pred_text)
            gt_wp = self._parse_waypoints(sample["gt_text"])
            if pred_wp and gt_wp:
                parse_ok += 1
                ades.append(self._compute_ade(pred_wp, gt_wp))
                fdes.append(self._compute_fde(pred_wp, gt_wp))

        n = len(self.samples)
        mean_ade = sum(ades) / len(ades) if ades else float("inf")
        mean_fde = sum(fdes) / len(fdes) if fdes else float("inf")
        parse_rate = parse_ok / n * 100 if n > 0 else 0

        result = {
            "step": state.global_step,
            "ADE_3s": round(mean_ade, 4),
            "FDE_3s": round(mean_fde, 4),
            "parse_rate": round(parse_rate, 1),
            "samples": n,
        }
        self.results.append(result)
        logger.info(f"  Step {state.global_step}: ADE@3s={mean_ade:.4f}m, "
                     f"FDE@3s={mean_fde:.4f}m, parse={parse_rate:.1f}%")

        metrics_path = os.path.join(args.output_dir, "trajectory_metrics_log.json")
        with open(metrics_path, "w") as f:
            json.dump(self.results, f, indent=2)

        model.train()


# ─── Main ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune VLMs on CoVLA trajectory prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_family", default="qwen2.5-vl",
                    choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--train_json", required=True,
                    help="Path to trajectory_train.json")
    p.add_argument("--val_json", default=None,
                    help="Path to trajectory_val.json for val loss tracking")
    p.add_argument("--eval_steps", type=int, default=None,
                    help="Eval on val set every N steps (default: same as save_steps)")
    p.add_argument("--eval_samples", type=int, default=200,
                    help="Max val samples for periodic eval (0=all)")
    p.add_argument("--images_base", default="data/",
                    help="Base directory for image paths")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_steps", type=int, default=3000)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--no_merger_lora", action="store_true")
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=401408)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_trajectory_samples", type=int, default=50,
                    help="Samples for ADE/FDE eval on each save (0=disable)")
    return p.parse_args()


def main():
    args = parse_args()
    reg = MODEL_REGISTRY[args.model_family]

    logger.info(f"Loading {args.model_name} ({args.model_family})...")
    model_cls = getattr(importlib.import_module("transformers"), reg["class_name"])
    model = model_cls.from_pretrained(
        args.model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = prepare_model_for_kbit_training(model)

    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    # LoRA
    targets = list(reg["lora_targets"])
    if not args.no_merger_lora:
        targets.extend(reg["merger_targets"])

    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=targets,
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    # Dataset
    dataset = TrajectoryDataset(
        json_path=args.train_json,
        images_base=args.images_base,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    # Val dataset (optional, for tracking val loss during training)
    val_dataset = None
    if args.val_json:
        val_dataset = TrajectoryDataset(
            json_path=args.val_json,
            images_base=args.images_base,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
        )
        if args.eval_samples > 0 and len(val_dataset) > args.eval_samples:
            val_dataset = torch.utils.data.Subset(
                val_dataset, list(range(args.eval_samples))
            )
            logger.info(f"Val subset: {len(val_dataset)} samples")

    # Set eval_steps default to save_steps
    eval_steps = args.eval_steps if args.eval_steps else args.save_steps

    # Training
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        eval_strategy="steps" if val_dataset else "no",
        eval_steps=eval_steps if val_dataset else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=10,
        logging_steps=10,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=args.num_workers > 0,
        dataloader_prefetch_factor=2 if args.num_workers > 0 else None,
        report_to="tensorboard",
        seed=args.seed,
        remove_unused_columns=False,
    )

    callbacks = []
    if not args.no_merger_lora:
        callbacks.append(MergerGradientCheck())
    if args.val_json and args.eval_trajectory_samples > 0:
        callbacks.append(EvalTrajectoryCallback(
            val_json=args.val_json,
            images_base=args.images_base,
            processor=processor,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            max_samples=args.eval_trajectory_samples,
        ))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=val_dataset,
        data_collator=TrajectoryCollator(processor),
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final"))
    logger.info(f"Done. Checkpoints at {args.output_dir}")


if __name__ == "__main__":
    main()
