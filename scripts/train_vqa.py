#!/usr/bin/env python3
"""Fine-tune VLMs on LingoQA with QLoRA.

Supports Qwen2.5-VL and Qwen3-VL of any size via --model_family and --model_name.
To add a new model family, add an entry to MODEL_REGISTRY.

Example:
    python scripts/train_vqa.py \
        --model_family qwen2.5-vl \
        --model_name Qwen/Qwen2.5-VL-3B-Instruct \
        --output_dir results/checkpoints/qwen2.5-3b-vqa
"""

import argparse
import importlib
import logging
import os

import pandas as pd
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
# To add a new model family, add an entry with:
#   class_name:     transformers model class
#   lora_targets:   LoRA target modules for the LLM backbone
#   merger_targets: Visual merger modules for LoRA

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

SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)


# ─── Dataset ─────────────────────────────────────────────────────────────

class LingoQADataset(torch.utils.data.Dataset):

    def __init__(self, parquet_paths, images_bases, min_pixels, max_pixels):
        self.samples = []
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

        for parquet_path, images_base in zip(parquet_paths, images_bases):
            df = pd.read_parquet(parquet_path)
            for _, row in df.iterrows():
                self.samples.append({
                    "question": row["question"],
                    "answer": row["answer"],
                    "frame_paths": [
                        os.path.join(images_base, p) for p in row["images"]
                    ],
                })

        logger.info(f"Loaded {len(self.samples)} training samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": s["frame_paths"],
                            "fps": 1.0,
                            "min_pixels": self.min_pixels,
                            "max_pixels": self.max_pixels,
                        },
                        {"type": "text", "text": s["question"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": s["answer"]}],
                },
            ]
        }


# ─── Collator ────────────────────────────────────────────────────────────

class VQACollator:

    def __init__(self, processor):
        self.processor = processor
        tok = processor.tokenizer
        self.im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_id = tok.encode("assistant", add_special_tokens=False)[0]
        self.nl_id = tok.encode("\n", add_special_tokens=False)[0]

    def __call__(self, batch):
        texts, all_videos = [], []
        for item in batch:
            text = self.processor.apply_chat_template(
                item["messages"], add_generation_prompt=False, tokenize=False
            )
            texts.append(text)
            _, vid_inputs = process_vision_info(item["messages"])
            if vid_inputs:
                all_videos.extend(vid_inputs)

        inputs = self.processor(
            text=texts,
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


# ─── Main ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune VLMs on LingoQA with QLoRA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_family", required=True,
                    choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--model_name", required=True,
                    help="HuggingFace model ID (e.g. Qwen/Qwen2.5-VL-3B-Instruct)")
    p.add_argument("--data_dir", default="data/raw/lingoqa")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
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
    dataset = LingoQADataset(
        parquet_paths=[
            os.path.join(args.data_dir, "action/train.parquet"),
            os.path.join(args.data_dir, "scenery/train.parquet"),
        ],
        images_bases=[
            os.path.join(args.data_dir, "action"),
            os.path.join(args.data_dir, "scenery"),
        ],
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
        save_total_limit=50,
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

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=VQACollator(processor),
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(os.path.join(args.output_dir, "final"))
    logger.info(f"Done. Checkpoints at {args.output_dir}")


if __name__ == "__main__":
    main()
