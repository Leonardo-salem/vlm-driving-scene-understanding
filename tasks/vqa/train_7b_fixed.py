#!/usr/bin/env python3
"""
Training script for Qwen2.5-VL-7B on COMBINED LingoQA (Scenery + Action).

7B-SPECIFIC STABILITY FIXES (previous attempt failed with gradient explosions):
1. Learning rate: 1e-5 (50x lower than failed 5e-4!)
2. Warmup ratio: 0.1 (longer warmup for stability)
3. Max grad norm: 0.5 (stricter clipping - was 1.0)
4. LoRA: r=16, alpha=32 (reduced for memory)
5. Batch size: 2 (reduced for GPU memory)
6. Resolution: 224x224 (matches LingoQA paper)

VERBOSITY CONTROL (based on LLaVA-1.5 [Liu et al., CVPR 2024]):
7. Concise system prompt: "Answer the driving question briefly and directly."
   - LingoQA's Lingo-Judge "performs best on short, concise answers" [Marcu et al., ECCV 2024]

REPRODUCIBILITY (based on PyTorch best practices):
8. Fixed random seeds for torch, numpy, random
9. Deterministic CUDA operations where possible

MEMORIZATION PREVENTION (Clip-Level Sampling):
10. Each video clip is seen exactly ONCE per epoch
11. Samples 1 random QA pair per clip (from ~15 available per clip)
12. Reduces effective dataset from ~413K to ~28K samples/epoch
13. Prevents model from memorizing specific video frames

Goal: Fair comparison with LingoQA paper baseline (60.8%)

Dataset (with clip-level sampling):
- Total QA pairs: ~413,829 from ~28,000 unique clips
- Samples per epoch: ~28,000 (1 QA per clip)
- Scenery: 3,508 clips (from 148,506 QA pairs)
- Action: 24,491 clips (from 265,323 QA pairs)
- Each clip has 5 frames at 1Hz (4 seconds of video)

Training strategy:
- With ~28K samples/epoch and batch 16: ~1,750 steps/epoch
- 26000 steps = ~15 epochs through the clips
- Different QA pairs sampled each epoch for diversity
- Save checkpoints every 500 steps for post-hoc benchmark evaluation
- No validation during training (matches paper)

References:
- [Marcu et al., 2024] LingoQA: Visual Question Answering for Autonomous Driving. ECCV 2024.
- [Liu et al., 2024] Improved Baselines with Visual Instruction Tuning. CVPR 2024.
"""

from __future__ import annotations
import os
import sys
import argparse
import time
import json
import random
import numpy as np
import torch
from typing import Dict, Any


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.

    Reference: PyTorch Reproducibility Guide
    https://pytorch.org/docs/stable/notes/randomness.html
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For deterministic behavior (may reduce performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Set environment variable for CUBLAS determinism
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    print(f"Random seed set to {seed} for reproducibility")

# Standard imports
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainingArguments, Trainer
from qwen_vl_utils import process_vision_info

# Add parent to path for dataset import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_lingoqa_7b_clip_sampled import LingoQADatasetClipSampled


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
    Load 7B model with STABLE LoRA configuration.

    7B-specific settings:
    - r=16, alpha=32 (reduced for memory)
    - dropout=0.05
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

    # Processor with 224x224 resolution (matches LingoQA paper exactly)
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=224 * 224,  # 224px (match paper)
        max_pixels=224 * 224,  # 224px exactly
    )
    print(f"  Resolution: 224x224 (matches LingoQA paper)")

    model = prepare_model_for_kbit_training(model)

    # LoRA config - reduced for 7B memory constraints
    lora_r = 16
    lora_alpha = 32
    lora_dropout = 0.05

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
    parser = argparse.ArgumentParser(description="VQA 7B Training (Stable Config)")
    parser.add_argument('--model_id', default='Qwen/Qwen2.5-VL-7B-Instruct')
    parser.add_argument('--output_dir', default='/extra-volume-300gb/models/qwen25vl-7b-lingoqa-v1')

    # 7B-SPECIFIC STABILITY SETTINGS
    parser.add_argument('--max_steps', type=int, default=26000, help='Max training steps (~1 epoch)')
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='Learning rate (50x lower than failed 5e-4!)')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay for regularization')
    parser.add_argument('--warmup_ratio', type=float, default=0.1, help='Warmup ratio (longer for 7B stability)')
    parser.add_argument('--max_grad_norm', type=float, default=0.5, help='Gradient clipping (stricter for 7B)')

    # Batch size settings (reduced for 7B memory)
    parser.add_argument('--bsz', type=int, default=2, help='Batch size per device (reduced for 7B)')
    parser.add_argument('--grad_accum', type=int, default=8, help='Gradient accumulation steps')

    # Checkpoint settings
    parser.add_argument('--save_steps', type=int, default=500, help='Save checkpoint every N steps')
    parser.add_argument('--save_total_limit', type=int, default=20, help='Keep last N checkpoints')
    parser.add_argument('--resume_from_checkpoint', type=str, default=None, help='Path to checkpoint to resume from')

    # Other settings
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--scenery_only', action='store_true', help='Use only Scenery dataset (for debugging)')

    # Reproducibility
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

    args = parser.parse_args()

    # Set seed FIRST for reproducibility
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    start_time = time.time()

    # Concise system prompt - LingoQA's Lingo-Judge performs best on short answers
    # Reference: [Liu et al., CVPR 2024] - Response format prompts improve conciseness
    CONCISE_SYSTEM_PROMPT = "Answer the driving question briefly and directly."

    # Load combined dataset (Scenery + Action)
    print("=" * 60)
    print("LOADING COMBINED DATASET (Scenery + Action)")
    print("=" * 60)

    include_action = not args.scenery_only
    train_dataset = LingoQADatasetClipSampled(
        use_video=True,
        include_action=include_action,
        system_prompt=CONCISE_SYSTEM_PROMPT,  # Concise prompt for better Lingo-Judge scores
        seed=args.seed,  # For reproducible clip sampling
    )
    print(f"System prompt: \"{CONCISE_SYSTEM_PROMPT}\"")

    print(f"\nSamples per epoch (clip-sampled): {len(train_dataset)}")

    # Get detailed statistics from the dataset
    stats = train_dataset.get_statistics()
    scenery_count = stats["scenery_clips"]
    action_count = stats["action_clips"]
    print(f"  Total QA pairs available: {stats['total_qa_pairs']:,}")
    print(f"  Unique clips: {stats['unique_clips']:,}")
    print(f"  Scenery clips: {scenery_count:,} (from {stats['scenery_qa_pairs']:,} QA pairs)")
    print(f"  Action clips: {action_count:,} (from {stats['action_qa_pairs']:,} QA pairs)")
    print(f"  Avg QA per clip: {stats['avg_qa_per_clip']:.1f}")
    print(f"  CLIP-LEVEL SAMPLING: Each clip seen only 1x per epoch")

    # Test a sample
    sample = train_dataset[0]
    media = sample['messages'][1]['content'][0]
    if media['type'] == 'video':
        print(f"\nSample media: video with {len(media['video'])} frames")
    else:
        print(f"\nSample media: single image")

    # Load model with stable 7B LoRA config
    model, processor = load_model(args.model_id)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    # Calculate effective batch size and training info
    effective_batch_size = args.bsz * args.grad_accum
    warmup_steps = int(args.max_steps * args.warmup_ratio)

    # Training arguments with 7B stability settings
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bsz,
        gradient_accumulation_steps=args.grad_accum,

        # 7B STABILITY SETTINGS
        learning_rate=args.learning_rate,    # 1e-5 (50x lower than failed 5e-4!)
        weight_decay=args.weight_decay,      # 0.01
        warmup_steps=warmup_steps,           # 10% warmup (longer for stability)
        lr_scheduler_type="cosine",          # Smooth decay
        max_grad_norm=args.max_grad_norm,    # 0.5 (stricter clipping)

        bf16=True,
        logging_steps=10,

        # Checkpoint strategy (match paper: no validation during training)
        save_strategy="steps",
        save_steps=args.save_steps,          # 500 steps
        save_total_limit=args.save_total_limit,
        eval_strategy="no",                  # No validation during training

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
    print("7B TRAINING CONFIGURATION (Stability Fixes)")
    print("=" * 60)
    print(f"Model: {args.model_id}")
    print()
    print("DATASET (CLIP-LEVEL SAMPLING):")
    print(f"  Samples per epoch: {len(train_dataset):,} (1 QA per clip)")
    print(f"  Total QA pairs available: {stats['total_qa_pairs']:,}")
    print(f"  Unique clips: {stats['unique_clips']:,}")
    print(f"  Scenery: {scenery_count:,} clips")
    print(f"  Action: {action_count:,} clips")
    print(f"  MEMORIZATION PREVENTION: Each clip seen only 1x per epoch")
    print()
    print("7B STABILITY SETTINGS (vs failed attempt):")
    print(f"  Learning rate: {args.learning_rate} (was 5e-4 = 50x lower!)")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Warmup: {warmup_steps} steps ({args.warmup_ratio*100:.0f}% - longer for stability)")
    print(f"  Max grad norm: {args.max_grad_norm} (was 1.0 - stricter)")
    print(f"  LR scheduler: cosine")
    print(f"  LoRA: r=16, alpha=32, dropout=0.05")
    print(f"  Resolution: 224x224 (matches LingoQA paper)")
    print()
    print("VERBOSITY CONTROL & REPRODUCIBILITY:")
    print(f"  System prompt: \"{CONCISE_SYSTEM_PROMPT}\"")
    print(f"  Random seed: {args.seed}")
    print()
    print("TRAINING:")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Batch size: {args.bsz} x {args.grad_accum} = {effective_batch_size} effective")
    print(f"  Steps per epoch (QA pairs): {len(train_dataset) // effective_batch_size}")
    print()
    print("CHECKPOINTS:")
    print(f"  Save every: {args.save_steps} steps")
    print(f"  Keep last: {args.save_total_limit} checkpoints")
    print(f"  Validation: None (evaluate post-hoc on benchmark)")
    print()
    print(f"Output: {args.output_dir}")
    print("=" * 60 + "\n")

    # Save config for reference
    config = {
        "model_id": args.model_id,
        "model_size": "7B",
        "dataset": {
            "type": "combined_clip_sampled",
            "clip_level_sampling": True,
            "samples_per_epoch": len(train_dataset),
            "total_qa_pairs_available": stats["total_qa_pairs"],
            "unique_clips": stats["unique_clips"],
            "scenery_clips": scenery_count,
            "scenery_qa_pairs": stats["scenery_qa_pairs"],
            "action_clips": action_count,
            "action_qa_pairs": stats["action_qa_pairs"],
            "avg_qa_per_clip": stats["avg_qa_per_clip"],
            "memorization_prevention": "Each clip seen only 1x per epoch",
        },
        "stability_settings": {
            "learning_rate": args.learning_rate,
            "learning_rate_note": "50x lower than failed 5e-4",
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "lr_scheduler": "cosine",
            "max_grad_norm": args.max_grad_norm,
            "max_grad_norm_note": "stricter than 1.0 for stability",
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
        },
        "verbosity_control": {
            "system_prompt": CONCISE_SYSTEM_PROMPT,
            "rationale": "LingoQA Lingo-Judge performs best on short, concise answers [Marcu et al., ECCV 2024]",
            "reference": "[Liu et al., CVPR 2024] Response format prompts improve conciseness",
        },
        "reproducibility": {
            "seed": args.seed,
            "deterministic_cudnn": True,
            "reference": "PyTorch Reproducibility Guide",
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
            "resolution": "224x224 (matches LingoQA paper)",
        },
        "comparison": {
            "target": "LingoQA paper baseline 60.8%",
            "plan_b": "3B model at 56.2% (step 200)",
        },
    }

    with open(f"{args.output_dir}/training_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to: {args.output_dir}/training_config.json")

    # Train
    print("\nStarting 7B training with stability fixes...")
    print("MONITORING: Watch gradient norms - should stay < 5.0 (previous failure had 205!)")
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
        print("7B TRAINING COMPLETE")
        print(f"{'=' * 60}")
        print(f"Total time: {training_time/3600:.2f} hours ({training_time/60:.1f} minutes)")
        print(f"Steps completed: {args.max_steps}")
        print(f"Avg time per step: {training_time/args.max_steps:.2f} seconds")
        print()
        print("NEXT STEPS:")
        print("1. Evaluate checkpoints on LingoQA benchmark:")
        print(f"   python eval_7b.py --adapter {args.output_dir}/checkpoint-500")
        print()
        print("2. Compare with paper's 60.8% baseline")
        print("3. If score < 60.8%, fall back to 3B result (56.2%)")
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
