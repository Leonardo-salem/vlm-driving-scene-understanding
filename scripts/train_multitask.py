#!/usr/bin/env python3
"""Fine-tune VLMs on all three driving tasks simultaneously with QLoRA.

Trains a single shared adapter on grounding (Talk2Car), VQA (LingoQA),
and trajectory prediction (CoVLA-Mini) using interleaved batches.

Supports Qwen2.5-VL via --model_family and --model_name.
To add a new model family, add an entry to MODEL_REGISTRY.

Example:
    python scripts/train_multitask.py \
        --model_family qwen2.5-vl \
        --model_name Qwen/Qwen2.5-VL-3B-Instruct \
        --train_json data/processed/multitask_train.json \
        --images_base data/ \
        --output_dir results/checkpoints/qwen2.5-3b-multitask \
        --max_steps 10000 --save_steps 1000 \
        --batch_size 2 --grad_accum 8
"""

import argparse
import importlib
import json
import logging
import math
import os
import re
import sys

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

# ─── Model Registry ─────────────────────────────────────────────────────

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

VQA_SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)


# ─── Dataset ─────────────────────────────────────────────────────────────

class MultiTaskDataset(torch.utils.data.Dataset):
    """Dataset that loads mixed-task samples from multitask_train.json.

    Auto-detects task type from sample ID prefix and constructs
    appropriate chat messages for each task:
      - talk2car_*  → grounding  → single image, no system prompt
      - lingoqa_*   → VQA        → 5 images as video, driving assistant prompt
      - covla_*     → trajectory  → single image, no system prompt
    """

    def __init__(self, json_path, images_base, min_pixels, max_pixels):
        with open(json_path) as f:
            self.data = json.load(f)
        self.images_base = images_base
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        logger.info(f"Loaded {len(self.data)} multi-task training samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        convs = sample["conversations"]
        human_text = convs[0]["value"]
        gpt_text = convs[1]["value"]
        images = sample["images"]

        # Strip <image> tags — processor handles image tokens
        text_only = human_text.replace("<image>", "").strip()

        # Detect task type from ID prefix
        sample_id = sample.get("id", "")

        if sample_id.startswith("lingoqa"):
            # VQA: 5 images → video format
            video_paths = [os.path.join(self.images_base, p) for p in images]
            user_content = [
                {"type": "video", "video": video_paths, "fps": 1.0,
                 "min_pixels": self.min_pixels, "max_pixels": self.max_pixels},
                {"type": "text", "text": text_only},
            ]
            system_prompt = VQA_SYSTEM_PROMPT
        else:
            # Grounding or Trajectory: single image
            image_path = os.path.join(self.images_base, images[0])
            user_content = [
                {"type": "image", "image": f"file://{image_path}",
                 "min_pixels": self.min_pixels, "max_pixels": self.max_pixels},
                {"type": "text", "text": text_only},
            ]
            system_prompt = None

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": gpt_text}]})

        return {"messages": messages}


# ─── Collator ────────────────────────────────────────────────────────────

class MultiTaskCollator:
    """Collates mixed batches with both images and videos.

    Handles the heterogeneous inputs from different tasks and applies
    label masking so loss is only computed on assistant response tokens.
    """

    def __init__(self, processor):
        self.processor = processor
        tok = processor.tokenizer
        self.im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_id = tok.encode("assistant", add_special_tokens=False)[0]
        self.nl_id = tok.encode("\n", add_special_tokens=False)[0]

    def __call__(self, batch):
        texts = []
        all_images = []
        all_videos = []

        for item in batch:
            text = self.processor.apply_chat_template(
                item["messages"], add_generation_prompt=False, tokenize=False
            )
            texts.append(text)
            img_inputs, vid_inputs = process_vision_info(item["messages"])
            if img_inputs:
                all_images.extend(img_inputs)
            if vid_inputs:
                all_videos.extend(vid_inputs)

        inputs = self.processor(
            text=texts,
            images=all_images or None,
            videos=all_videos or None,
            padding=True,
            return_tensors="pt",
        )

        labels = inputs["input_ids"].clone()
        for b in range(labels.shape[0]):
            self._mask_labels(labels[b])
        inputs["labels"] = labels
        return inputs

    def _mask_labels(self, ids):
        """Only compute loss on assistant response tokens.

        Finds: <|im_start|> assistant \\n RESPONSE <|im_end|>
        Unmasks RESPONSE and <|im_end|>, everything else is -100.
        """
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



class EvalMultitaskCallback(TrainerCallback):
    """Evaluate trajectory ADE/FDE and grounding AP50 on val samples after each save.

    Uses the same in-memory model (no subprocess, no OOM).
    VQA is skipped (requires LingoJudge, a separate model).
    """

    def __init__(self, trajectory_val_json, grounding_val_json, images_base,
                 processor, min_pixels, max_pixels, max_samples=20):
        self.processor = processor
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.results = []

        # Load trajectory val samples
        self.traj_samples = []
        if trajectory_val_json and os.path.exists(trajectory_val_json):
            with open(trajectory_val_json) as f:
                data = json.load(f)
            for item in data[:max_samples]:
                convs = item["conversations"]
                self.traj_samples.append({
                    "human_text": convs[0]["value"],
                    "gt_text": convs[1]["value"],
                    "image_path": os.path.join(images_base, item["images"][0]),
                })
            logger.info(f"EvalMultitaskCallback: {len(self.traj_samples)} trajectory samples")

        # Load grounding val samples
        self.ground_samples = []
        if grounding_val_json and os.path.exists(grounding_val_json):
            with open(grounding_val_json) as f:
                data = json.load(f)
            for item in data[:max_samples]:
                convs = item["conversations"]
                self.ground_samples.append({
                    "human_text": convs[0]["value"],
                    "gt_text": convs[1]["value"],
                    "image_path": os.path.join(images_base, item["images"][0]),
                })
            logger.info(f"EvalMultitaskCallback: {len(self.ground_samples)} grounding samples")

    # ── Trajectory helpers ──

    def _parse_waypoints(self, text):
        matches = re.findall(
            r"t=[\d.]+s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)", text)
        if matches:
            return [(float(x), float(y)) for x, y in matches]
        matches = re.findall(
            r"\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)", text)
        if len(matches) >= 2:
            return [(float(x), float(y)) for x, y in matches]
        return None

    def _compute_ade(self, pred, gt):
        n = min(len(pred), len(gt))
        if n == 0:
            return float("inf")
        return sum(math.sqrt((pred[i][0] - gt[i][0])**2 + (pred[i][1] - gt[i][1])**2)
                   for i in range(n)) / n

    def _compute_fde(self, pred, gt):
        n = min(len(pred), len(gt))
        if n == 0:
            return float("inf")
        return math.sqrt((pred[n-1][0] - gt[n-1][0])**2 + (pred[n-1][1] - gt[n-1][1])**2)

    # ── Grounding helpers ──

    def _parse_bbox(self, text):
        matches = re.findall(r"\((\d+),\s*(\d+)\)", text)
        if len(matches) >= 2:
            x1, y1 = int(matches[0][0]), int(matches[0][1])
            x2, y2 = int(matches[1][0]), int(matches[1][1])
            return (x1, y1, x2, y2)
        return None

    def _compute_iou(self, pred, gt):
        x1 = max(pred[0], gt[0])
        y1 = max(pred[1], gt[1])
        x2 = min(pred[2], gt[2])
        y2 = min(pred[3], gt[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_p = (pred[2] - pred[0]) * (pred[3] - pred[1])
        area_g = (gt[2] - gt[0]) * (gt[3] - gt[1])
        union = area_p + area_g - inter
        return inter / union if union > 0 else 0.0

    # ── Inference helper ──

    def _generate(self, model, sample, is_video=False):
        text_only = sample["human_text"].replace("<image>", "").strip()
        if is_video:
            user_content = [
                {"type": "video", "video": sample["video_paths"], "fps": 1.0,
                 "min_pixels": self.min_pixels, "max_pixels": self.max_pixels},
                {"type": "text", "text": text_only},
            ]
        else:
            user_content = [
                {"type": "image", "image": f"file://{sample['image_path']}",
                 "min_pixels": self.min_pixels, "max_pixels": self.max_pixels},
                {"type": "text", "text": text_only},
            ]
        messages = [{"role": "user", "content": user_content}]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)
        from qwen_vl_utils import process_vision_info
        img_inputs, vid_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=img_inputs or None,
            videos=vid_inputs or None,
            return_tensors="pt", padding=True,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=512,
                do_sample=False, temperature=None, top_p=None)
        return self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True)[0]

    # ── Main eval hook ──

    def on_save(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        logger.info(f"Running multitask eval at step {state.global_step}...")
        model.eval()

        result = {"step": state.global_step}

        # Trajectory eval
        if self.traj_samples:
            ades, fdes, parse_ok = [], [], 0
            for sample in self.traj_samples:
                pred_text = self._generate(model, sample)
                pred_wp = self._parse_waypoints(pred_text)
                gt_wp = self._parse_waypoints(sample["gt_text"])
                if pred_wp and gt_wp:
                    parse_ok += 1
                    ades.append(self._compute_ade(pred_wp, gt_wp))
                    fdes.append(self._compute_fde(pred_wp, gt_wp))
            n = len(self.traj_samples)
            result["traj_ADE_3s"] = round(sum(ades) / len(ades), 4) if ades else float("inf")
            result["traj_FDE_3s"] = round(sum(fdes) / len(fdes), 4) if fdes else float("inf")
            result["traj_parse_rate"] = round(parse_ok / n * 100, 1) if n > 0 else 0
            logger.info(f"  Trajectory: ADE={result['traj_ADE_3s']:.4f}m, "
                        f"FDE={result['traj_FDE_3s']:.4f}m, parse={result['traj_parse_rate']:.1f}%")

        # Grounding eval
        if self.ground_samples:
            hits, parse_ok = 0, 0
            for sample in self.ground_samples:
                pred_text = self._generate(model, sample)
                pred_bbox = self._parse_bbox(pred_text)
                gt_bbox = self._parse_bbox(sample["gt_text"])
                if pred_bbox and gt_bbox:
                    parse_ok += 1
                    iou = self._compute_iou(pred_bbox, gt_bbox)
                    if iou >= 0.5:
                        hits += 1
            n = len(self.ground_samples)
            result["ground_AP50"] = round(hits / n * 100, 1) if n > 0 else 0
            result["ground_parse_rate"] = round(parse_ok / n * 100, 1) if n > 0 else 0
            logger.info(f"  Grounding: AP50={result['ground_AP50']:.1f}%, "
                        f"parse={result['ground_parse_rate']:.1f}%")

        self.results.append(result)
        logger.info(f"  Step {state.global_step} eval complete.")

        # Save metrics log
        metrics_path = os.path.join(args.output_dir, "multitask_metrics_log.json")
        with open(metrics_path, "w") as f:
            json.dump(self.results, f, indent=2)

        model.train()

# ─── Main ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune VLMs on multi-task driving data with QLoRA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_family", default="qwen2.5-vl",
                    choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct",
                    help="HuggingFace model ID")
    p.add_argument("--train_json", required=True,
                    help="Path to multitask_train.json")
    p.add_argument("--images_base", default="data/",
                    help="Base directory for image paths in the JSON")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_steps", type=int, default=10000)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--no_merger_lora", action="store_true",
                    help="Disable LoRA on visual merger")
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=401408)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume_from_checkpoint", type=str, default=None,
                    help="Path to checkpoint to resume from")
    p.add_argument("--eval_steps", type=int, default=200,
                    help="Run eval every N steps (0=disable)")
    p.add_argument("--eval_max_samples", type=int, default=20,
                    help="Max samples per task for in-memory eval")
    p.add_argument("--trajectory_val_json", default="data/processed/trajectory_val.json",
                    help="Path to trajectory val JSON for eval callback")
    p.add_argument("--grounding_val_json", default="data/processed/grounding_val.json",
                    help="Path to grounding val JSON for eval callback")
    return p.parse_args()


def main():
    args = parse_args()
    reg = MODEL_REGISTRY[args.model_family]

    # Load model (QLoRA 4-bit)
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
    dataset = MultiTaskDataset(
        json_path=args.train_json,
        images_base=args.images_base,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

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
    if args.eval_max_samples > 0:
        callbacks.append(EvalMultitaskCallback(
            trajectory_val_json=args.trajectory_val_json,
            grounding_val_json=args.grounding_val_json,
            images_base=args.images_base,
            processor=processor,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            max_samples=args.eval_max_samples,
        ))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=MultiTaskCollator(processor),
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(os.path.join(args.output_dir, "final"))
    logger.info(f"Done. Checkpoints at {args.output_dir}")


if __name__ == "__main__":
    main()
