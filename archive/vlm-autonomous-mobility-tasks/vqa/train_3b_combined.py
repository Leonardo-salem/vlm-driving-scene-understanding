#!/usr/bin/env python3
"""
Training script for Qwen2.5-VL-3B on COMBINED LingoQA (Scenery + Action).

Key anti-overfitting measures implemented:
1. Learning rate: 2e-5 (reduced from 5e-4 - 25x lower)
2. Weight decay: 0.01 (added regularization)
3. LoRA rank: r=16, alpha=32 (increased capacity for larger dataset)
4. LoRA dropout: 0.1
5. Warmup ratio: 0.03 (gradual warmup)
6. Gradient clipping: max_grad_norm=1.0

Dataset:
- Combined: ~413,829 QA pairs from ~28,000 unique clips
- Scenery: 148,506 samples (3,508 clips)
- Action: 265,323 samples (24,491 clips)

Training strategy:
- 3000 steps (each clip seen ~1.7x on average)
- Save checkpoints every 500 steps for post-hoc benchmark evaluation
- No validation during training (matches paper)
"""

from __future__ import annotations
import os
import sys
import argparse
import time
import json
import torch
from typing import Dict, Any

# Standard imports
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainingArguments, Trainer
from qwen_vl_utils import process_vision_info

# Add parent to path for dataset import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_lingoqa_3b import LingoQADatasetCombined3B


def build_collator(processor):
    """Collator for VLM training with video support."""
    IGNORE_INDEX = -100
    IMAGE_TOKENS = [151652, 151653, 151655]  # Qwen2.5-VL special tokens

    def collate(batch: list[dict]) -> Dict[str, Any]:
        texts = []
        all_images = []
        all_videos = []

        for item in batch:
            messages = item["messages"]
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)

            # process_vision_info handles both image and video
            image_inputs, video_inputs = process_vision_info(messages)

            if image_inputs:
                all_images.append(image_inputs[0] if isinstance(image_inputs, list) else image_inputs)
            if video_inputs:
                all_videos.append(video_inputs[0] if isinstance(video_inputs, list) else video_inputs)

        # Process with appropriate media type
        inputs = processor(
            text=texts,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            return_tensors='pt',
            padding=True,
            truncation=False
        )

        labels = inputs["input_ids"].clone()

        # Mask image/video tokens
        for img_token_id in IMAGE_TOKENS:
            labels[labels == img_token_id] = IGNORE_INDEX

        # Mask everything except assistant response
        for batch_idx in range(labels.shape[0]):
            input_ids = inputs["input_ids"][batch_idx]
            text_decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
            assistant_start = text_decoded.rfind("<|im_start|>assistant")

            if assistant_start == -1:
                labels[batch_idx, :] = IGNORE_INDEX
                continue

            answer_start_char = text_decoded.find("\n", assistant_start) + 1
            answer_end_char = text_decoded.find("<|im_end|>", answer_start_char)

            if answer_end_char == -1:
                answer_end_char = len(text_decoded)

            prefix_text = text_decoded[:answer_start_char]
            prefix_tokens = processor.tokenizer.encode(prefix_text, add_special_tokens=False)
            labels[batch_idx, :len(prefix_tokens)] = IGNORE_INDEX

            if answer_end_char < len(text_decoded):
                full_text_until_answer_end = text_decoded[:answer_end_char]
                tokens_until_answer_end = processor.tokenizer.encode(
                    full_text_until_answer_end,
                    add_special_tokens=False
                )
                labels[batch_idx, len(tokens_until_answer_end):] = IGNORE_INDEX

        if processor.tokenizer.pad_token_id is not None:
            labels[labels == processor.tokenizer.pad_token_id] = IGNORE_INDEX

        inputs["labels"] = labels
        return inputs

    return collate


def load_model(model_id: str):
    """
    Load model with anti-overfitting LoRA configuration.

    LoRA settings (increased capacity for larger dataset):
    - r=16 (increased from 8)
    - alpha=32
    - dropout=0.1
    """
    print(f"Loading model: {model_id}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = Qwen25VL.from_pretrained(
        model_id,
        device_map='auto',
        torch_dtype=torch.bfloat16,
        quantization_config=bnb
    )

    # Processor with reduced resolution for speed (336-512px)
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=256 * 28 * 28,  # ~336px
        max_pixels=512 * 28 * 28,  # ~512px
    )
    print(f"  Resolution: 336-512px (reduced for speed)")

    model = prepare_model_for_kbit_training(model)

    # LoRA config with increased capacity for larger dataset
    lora_r = 16
    lora_alpha = 32
    lora_dropout = 0.1

    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                       'gate_proj', 'up_proj', 'down_proj',
                       'visual.merger.mlp.0', 'visual.merger.mlp.2'],
        task_type='CAUSAL_LM'
    )

    model = get_peft_model(model, peft_cfg)
    print(f"  LoRA: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")

    return model, processor


def main():
    parser = argparse.ArgumentParser(description="VQA 3B Combined Training (Anti-Overfitting)")
    parser.add_argument('--model_id', default='Qwen/Qwen2.5-VL-3B-Instruct')
    parser.add_argument('--output_dir', default='/extra-volume-300gb/models/qwen25vl-3b-lingoqa-combined')

    # Anti-overfitting hyperparameters
    parser.add_argument('--max_steps', type=int, default=3000, help='Max training steps')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate (reduced from 5e-4)')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay for regularization')
    parser.add_argument('--warmup_ratio', type=float, default=0.03, help='Warmup ratio')

    # Batch size settings
    parser.add_argument('--bsz', type=int, default=4, help='Batch size per device')
    parser.add_argument('--grad_accum', type=int, default=4, help='Gradient accumulation steps')

    # Checkpoint settings
    parser.add_argument('--save_steps', type=int, default=500, help='Save checkpoint every N steps')
    parser.add_argument('--save_total_limit', type=int, default=10, help='Keep last N checkpoints')
    parser.add_argument('--resume_from_checkpoint', type=str, default=None, help='Path to checkpoint to resume from')

    # Other settings
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--scenery_only', action='store_true', help='Use only Scenery dataset (for debugging)')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    start_time = time.time()

    # Load combined dataset (Scenery + Action)
    print("=" * 60)
    print("LOADING COMBINED DATASET (Scenery + Action)")
    print("=" * 60)

    include_action = not args.scenery_only
    train_dataset = LingoQADatasetCombined3B(
        use_video=True,
        include_action=include_action,
    )

    print(f"\nTotal samples: {len(train_dataset)}")

    # Count by source
    scenery_count = sum(1 for s in train_dataset.samples if s["source"] == "scenery")
    action_count = sum(1 for s in train_dataset.samples if s["source"] == "action")
    print(f"  Scenery: {scenery_count} samples")
    print(f"  Action: {action_count} samples")

    # Test a sample
    sample = train_dataset[0]
    media = sample['messages'][1]['content'][0]
    if media['type'] == 'video':
        print(f"\nSample media: video with {len(media['video'])} frames")
    else:
        print(f"\nSample media: single image")

    # Load model with anti-overfitting LoRA config
    model, processor = load_model(args.model_id)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    # Calculate effective batch size and training info
    effective_batch_size = args.bsz * args.grad_accum
    warmup_steps = int(args.max_steps * args.warmup_ratio)

    # Training arguments with anti-overfitting settings
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bsz,
        gradient_accumulation_steps=args.grad_accum,

        # Anti-overfitting settings
        learning_rate=args.learning_rate,  # 2e-5 (reduced from 5e-4)
        weight_decay=args.weight_decay,     # 0.01 (added regularization)
        warmup_steps=warmup_steps,          # Gradual warmup
        lr_scheduler_type="cosine",         # Smooth decay
        max_grad_norm=1.0,                  # Clip gradients

        bf16=True,
        logging_steps=10,

        # Checkpoint strategy (match paper: no validation during training)
        save_strategy="steps",
        save_steps=args.save_steps,         # 500 steps
        save_total_limit=args.save_total_limit,
        eval_strategy="no",                 # No validation during training

        remove_unused_columns=False,

        # Dataloader optimizations
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=2,

        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        report_to="none",
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=build_collator(processor),
        tokenizer=processor.tokenizer if hasattr(processor, 'tokenizer') else processor,
    )

    # Print configuration
    print("\n" + "=" * 60)
    print("COMBINED TRAINING CONFIGURATION (Anti-Overfitting)")
    print("=" * 60)
    print(f"Model: {args.model_id}")
    print()
    print("DATASET:")
    print(f"  Total samples: {len(train_dataset)}")
    print(f"  Scenery: {scenery_count}")
    print(f"  Action: {action_count}")
    print(f"  Unique clips: ~28,000")
    print()
    print("ANTI-OVERFITTING SETTINGS:")
    print(f"  Learning rate: {args.learning_rate} (vs 5e-4 = 25x lower)")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Warmup steps: {warmup_steps} ({args.warmup_ratio*100:.0f}% of {args.max_steps})")
    print(f"  LR scheduler: cosine")
    print(f"  Max grad norm: 1.0")
    print(f"  LoRA: r=16, alpha=32, dropout=0.1")
    print()
    print("TRAINING:")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Batch size: {args.bsz} x {args.grad_accum} = {effective_batch_size} effective")
    print(f"  Steps per epoch (QA pairs): {len(train_dataset) // effective_batch_size}")
    print(f"  Avg clip exposure: ~{args.max_steps * effective_batch_size / 28000:.1f}x")
    print()
    print("CHECKPOINTS:")
    print(f"  Save every: {args.save_steps} steps")
    print(f"  Checkpoints: {list(range(args.save_steps, args.max_steps + 1, args.save_steps))}")
    print(f"  Validation: None (evaluate post-hoc on benchmark)")
    print()
    print(f"Output: {args.output_dir}")
    print("=" * 60 + "\n")

    # Save config for reference
    config = {
        "model_id": args.model_id,
        "dataset": {
            "type": "combined",
            "total_samples": len(train_dataset),
            "scenery_samples": scenery_count,
            "action_samples": action_count,
            "unique_clips": "~28000",
        },
        "anti_overfitting": {
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "lr_scheduler": "cosine",
            "max_grad_norm": 1.0,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.1,
        },
        "training": {
            "max_steps": args.max_steps,
            "batch_size": args.bsz,
            "grad_accum": args.grad_accum,
            "effective_batch_size": effective_batch_size,
            "save_steps": args.save_steps,
        },
        "video": {
            "use_video": True,
            "num_frames": 5,
            "fps": 1.0,
            "resolution": "336-512px",
        },
    }

    with open(f"{args.output_dir}/training_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to: {args.output_dir}/training_config.json")

    # Train
    print("\nStarting combined training with anti-overfitting settings...")
    if args.resume_from_checkpoint:
        print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
    try:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

        # Save final model
        trainer.save_model(f"{args.output_dir}/final")
        print(f"\nFinal model saved to: {args.output_dir}/final")

        # Save training info
        training_time = time.time() - start_time
        training_info = {
            **config,
            "training_time_seconds": training_time,
            "training_time_minutes": training_time / 60,
            "training_time_hours": training_time / 3600,
            "completed": True,
        }

        with open(f"{args.output_dir}/training_info.json", "w") as f:
            json.dump(training_info, f, indent=2)

        print(f"\n{'=' * 60}")
        print("TRAINING COMPLETE")
        print(f"{'=' * 60}")
        print(f"Total time: {training_time/3600:.2f} hours ({training_time/60:.1f} minutes)")
        print(f"Steps completed: {args.max_steps}")
        print(f"Avg time per step: {training_time/args.max_steps:.2f} seconds")
        print()
        print("NEXT STEPS:")
        print("1. Evaluate checkpoints on LingoQA benchmark:")
        print(f"   python auto_evaluate_checkpoints.py \\")
        print(f"     --model_dir {args.output_dir} \\")
        print(f"     --output_dir {args.output_dir}/eval_results")
        print()
        print("2. Compare with paper's 60.8% baseline")
        print(f"{'=' * 60}\n")

    except Exception as e:
        import traceback
        print(f"Training error: {e}")
        traceback.print_exc()

        # Save partial info
        training_time = time.time() - start_time
        error_info = {
            **config,
            "training_time_seconds": training_time,
            "completed": False,
            "error": str(e),
        }
        with open(f"{args.output_dir}/training_error.json", "w") as f:
            json.dump(error_info, f, indent=2)


if __name__ == '__main__':
    main()
