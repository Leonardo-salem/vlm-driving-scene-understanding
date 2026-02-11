#!/usr/bin/env python3
"""VQA v3: Custom HF Trainer + PEFT training for Qwen2.5-VL-3B on LingoQA.

Key features vs LLaMA-Factory approach:
- LoRA on visual.merger.mlp.{0,2} (controlled, not full unfreeze)
- 336-512px resolution per frame (4x higher than v1)
- On-the-fly vision processing in collator
- Video format with 3D RoPE temporal embeddings
"""

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)


class LingoQADataset(Dataset):
    """Combined LingoQA dataset loading from action + scenery parquets."""

    def __init__(self, action_parquet, scenery_parquet, data_root, system_prompt=SYSTEM_PROMPT,
                 min_pixels=1024, max_pixels=100352):
        self.data_root = data_root
        self.system_prompt = system_prompt
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.samples = []

        # Load action data
        if action_parquet and os.path.exists(action_parquet):
            action_df = pd.read_parquet(action_parquet)
            action_base = os.path.join(data_root, "action")
            for _, row in action_df.iterrows():
                frame_paths = [os.path.join(action_base, p) for p in row["images"]]
                self.samples.append((frame_paths, row["question"], row["answer"]))
            logger.info(f"Loaded {len(action_df)} action samples")

        # Load scenery data
        if scenery_parquet and os.path.exists(scenery_parquet):
            scenery_df = pd.read_parquet(scenery_parquet)
            scenery_base = os.path.join(data_root, "scenery")
            for _, row in scenery_df.iterrows():
                frame_paths = [os.path.join(scenery_base, p) for p in row["images"]]
                self.samples.append((frame_paths, row["question"], row["answer"]))
            logger.info(f"Loaded {len(scenery_df)} scenery samples")

        logger.info(f"Total training samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_paths, question, answer = self.samples[idx]
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": frame_paths,
                        "fps": 1.0,
                        "min_pixels": self.min_pixels,
                        "max_pixels": self.max_pixels,
                    },
                    {"type": "text", "text": question},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            },
        ]
        return {"messages": messages}


class VQACollator:
    """Data collator that processes vision info on-the-fly per batch."""

    def __init__(self, processor):
        self.processor = processor
        # Token IDs for label masking
        tok = processor.tokenizer
        self.im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_id = tok.encode("assistant", add_special_tokens=False)[0]
        self.nl_id = tok.encode("\n", add_special_tokens=False)[0]
        self.pad_id = tok.pad_token_id

    def _mask_labels(self, input_ids):
        """Mask all tokens except assistant response content.

        The pattern in input_ids is:
          ... <|im_start|> assistant \n RESPONSE <|im_end|> ...

        We keep RESPONSE and <|im_end|> (so model learns to stop).
        Everything else is masked with IGNORE_INDEX.
        """
        labels = input_ids.clone()
        batch_size, seq_len = labels.shape

        for b in range(batch_size):
            ids = labels[b]
            # Start by masking everything
            mask = torch.ones(seq_len, dtype=torch.bool)

            # Find assistant response regions
            i = 0
            while i < seq_len - 2:
                if (
                    ids[i].item() == self.im_start_id
                    and ids[i + 1].item() == self.assistant_id
                    and ids[i + 2].item() == self.nl_id
                ):
                    # Found <|im_start|>assistant\n — response starts at i+3
                    resp_start = i + 3
                    # Find the matching <|im_end|>
                    resp_end = resp_start
                    while resp_end < seq_len and ids[resp_end].item() != self.im_end_id:
                        resp_end += 1
                    # Include <|im_end|> token in loss (teaches model to stop)
                    if resp_end < seq_len:
                        resp_end += 1
                    # Unmask the response region
                    mask[resp_start:resp_end] = False
                    i = resp_end
                else:
                    i += 1

            # Also mask padding
            mask[ids == self.pad_id] = True

            labels[b][mask] = IGNORE_INDEX

        return labels

    def __call__(self, batch):
        texts = []
        all_images = []
        all_videos = []

        for item in batch:
            messages = item["messages"]
            text = self.processor.apply_chat_template(
                messages, add_generation_prompt=False, tokenize=False
            )
            texts.append(text)

            img_inputs, vid_inputs = process_vision_info(messages)
            if img_inputs:
                all_images.extend(img_inputs)
            if vid_inputs:
                all_videos.extend(vid_inputs)

        inputs = self.processor(
            text=texts,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            padding=True,
            return_tensors="pt",
        )

        inputs["labels"] = self._mask_labels(inputs["input_ids"])
        return inputs


class GradientCheckCallback(TrainerCallback):
    """Verify merger LoRA gradients are non-zero during training.

    Checks at on_pre_optimizer_step (before zero_grad clears gradients).
    Also logs initial and post-training merger LoRA weight norms to verify
    they changed during training.
    """

    def __init__(self):
        self.checked_grads = False
        self.initial_norms = {}

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        """Record initial merger LoRA weight norms."""
        for name, param in model.named_parameters():
            if "merger" in name and "lora" in name:
                self.initial_norms[name] = param.data.norm().item()
                logger.info(f"  Initial merger weight norm: {name} = {self.initial_norms[name]:.6f}")

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        """Check gradients before optimizer.zero_grad() clears them."""
        if self.checked_grads:
            return
        self.checked_grads = True

        merger_grads = {}
        for name, param in model.named_parameters():
            if "merger" in name and "lora" in name:
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    merger_grads[name] = grad_norm
                else:
                    merger_grads[name] = None

        if not merger_grads:
            logger.warning("No merger LoRA parameters found!")
            return

        has_grads = any(v is not None and v > 0 for v in merger_grads.values())
        for name, norm in merger_grads.items():
            status = f"{norm:.6f}" if norm is not None else "None (no gradient)"
            logger.info(f"  Merger grad: {name} = {status}")

        if has_grads:
            logger.info("Merger LoRA gradients are non-zero — training is working correctly.")
        else:
            logger.error(
                "ALL merger LoRA gradients are ZERO or None! This is likely PEFT #2880. "
                "Try disabling gradient_checkpointing or removing merger from LoRA targets."
            )

    def on_train_end(self, args, state, control, model=None, **kwargs):
        """Check if merger LoRA weights changed during training."""
        for name, param in model.named_parameters():
            if "merger" in name and "lora" in name and name in self.initial_norms:
                final_norm = param.data.norm().item()
                initial_norm = self.initial_norms[name]
                changed = abs(final_norm - initial_norm) > 1e-8
                logger.info(
                    f"  Merger weight: {name} | "
                    f"initial={initial_norm:.6f} final={final_norm:.6f} | "
                    f"{'CHANGED' if changed else 'UNCHANGED'}"
                )


class LoggingCallback(TrainerCallback):
    """Log training progress with loss values."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            logger.info(
                f"Step {state.global_step}/{state.max_steps} | "
                f"Loss: {logs['loss']:.4f} | "
                f"LR: {logs.get('learning_rate', 0):.2e}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description="VQA v3 Training")
    parser.add_argument(
        "--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Base model name or path",
    )
    parser.add_argument(
        "--output_dir", default="results/checkpoints/qwen2.5-3b_vqa_v3",
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--data_root", default="data/raw/lingoqa",
        help="Root directory containing action/ and scenery/ subdirs",
    )
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--min_pixels", type=int, default=128 * 28 * 28)  # 100,352
    parser.add_argument("--max_pixels", type=int, default=256 * 28 * 28)  # 200,704
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no_merger_lora", action="store_true",
        help="Disable LoRA on visual merger (fallback if zero gradients)",
    )
    parser.add_argument(
        "--resume_from_checkpoint", default=None,
        help="Path to checkpoint to resume from",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("VQA v3 Training — Custom HF Trainer + PEFT")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Max steps: {args.max_steps}")
    logger.info(f"Effective batch size: {args.batch_size * args.grad_accum}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Resolution: {args.min_pixels}-{args.max_pixels} pixels")
    logger.info(f"LoRA rank: {args.lora_rank}, alpha: {args.lora_alpha}")
    logger.info(f"Merger LoRA: {'disabled' if args.no_merger_lora else 'enabled'}")

    # --- Load model with 4-bit quantization ---
    logger.info("Loading model with QLoRA (4-bit NF4)...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    # --- Load processor with resolution settings ---
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    # --- Prepare for QLoRA ---
    logger.info("Preparing model for k-bit training...")
    model = prepare_model_for_kbit_training(model)

    # --- LoRA configuration ---
    # Target language model layers + visual merger MLP.
    # Exclude ViT blocks (visual.blocks.*) — they also have q_proj/up_proj etc.
    # but applying LoRA there wastes VRAM and trains the frozen vision encoder.
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    if not args.no_merger_lora:
        target_modules.extend(["visual.merger.mlp.0", "visual.merger.mlp.2"])

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
        exclude_modules=".*visual\\.blocks.*",
        task_type="CAUSAL_LM",
    )

    logger.info("Applying LoRA adapters...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Verify merger LoRA was applied
    merger_params = [
        n for n, p in model.named_parameters()
        if "merger" in n and p.requires_grad
    ]
    if not args.no_merger_lora:
        if merger_params:
            logger.info(f"Merger LoRA parameters ({len(merger_params)}):")
            for n in merger_params:
                logger.info(f"  {n}")
        else:
            logger.error(
                "No trainable merger parameters found! "
                "LoRA may not have been applied to visual.merger.mlp layers."
            )
            sys.exit(1)

    # --- Dataset ---
    logger.info("Loading dataset...")
    action_parquet = os.path.join(args.data_root, "action", "train.parquet")
    scenery_parquet = os.path.join(args.data_root, "scenery", "train.parquet")

    train_dataset = LingoQADataset(
        action_parquet=action_parquet,
        scenery_parquet=scenery_parquet,
        data_root=args.data_root,
        system_prompt=SYSTEM_PROMPT,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    # --- Collator ---
    collator = VQACollator(processor)

    # --- Training arguments ---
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
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=10,
        logging_steps=args.logging_steps,
        eval_strategy="no",
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True if args.num_workers > 0 else False,
        dataloader_prefetch_factor=2 if args.num_workers > 0 else None,
        report_to="tensorboard",
        seed=args.seed,
        remove_unused_columns=False,
        optim="adamw_torch_fused",
    )

    # --- Trainer ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=[GradientCheckCallback(), LoggingCallback()],
    )

    # --- Train ---
    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # --- Save final model ---
    logger.info("Saving final model...")
    trainer.save_model()
    processor.save_pretrained(args.output_dir)

    logger.info("Training complete!")
    logger.info(f"Checkpoints saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
