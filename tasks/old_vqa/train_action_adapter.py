#!/usr/bin/env python3
"""
Train Action adapter initialized from checkpoint-400 (Scenery adapter).
Uses same hyperparameters as Scenery training for consistency.

This is a NEW script for MoE approach - does NOT modify train_improved.py.
"""

from __future__ import annotations
import argparse
import torch
from typing import Dict, Any
from transformers import AutoProcessor, BitsAndBytesConfig, TrainingArguments, Trainer
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from qwen_vl_utils import process_vision_info
from dataset_lingoqa import LingoQADataset

def build_collator(processor):
    """Reuse exact same collator logic from train_improved.py"""
    IGNORE_INDEX = -100
    IMAGE_TOKENS = [151652, 151653, 151655]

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

            image_inputs, video_inputs = process_vision_info(messages)
            if image_inputs:
                all_images.append(image_inputs[0] if isinstance(image_inputs, list) else image_inputs)
            if video_inputs:
                all_videos.append(video_inputs[0] if isinstance(video_inputs, list) else video_inputs)

        inputs = processor(
            text=texts,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            return_tensors='pt',
            padding=True,
            truncation=False
        )

        labels = inputs["input_ids"].clone()

        for img_token_id in IMAGE_TOKENS:
            labels[labels == img_token_id] = IGNORE_INDEX

        for batch_idx in range(labels.shape[0]):
            input_ids = inputs["input_ids"][batch_idx]
            text_decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)

            assistant_start = text_decoded.rfind("<|im_start|>assistant")

            if assistant_start == -1:
                print(f"WARNING: No assistant tag found in batch {batch_idx}")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--action_parquet', default='/data/lingoqa/action/train.parquet')
    ap.add_argument('--model_id', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--scenery_checkpoint',
                    default='/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa/checkpoint-400',
                    help='Checkpoint-400 (Scenery) to initialize from')
    ap.add_argument('--out',
                    default='/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-action-adapter')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--bsz', type=int, default=1)
    ap.add_argument('--grad_accum', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-5)  # Same as Scenery training
    ap.add_argument('--resume_from_checkpoint', type=str, default=None)
    ap.add_argument('--max_steps', type=int, default=-1)
    args = ap.parse_args()

    print("=" * 80)
    print("ACTION ADAPTER TRAINING")
    print("=" * 80)
    print(f"Action data: {args.action_parquet}")
    print(f"Initializing from: {args.scenery_checkpoint}")
    print(f"Output directory: {args.out}")
    print(f"Learning rate: {args.lr}")
    print(f"Effective batch size: {args.bsz * args.grad_accum}")
    print("=" * 80)

    # Create action train index CSV from parquet
    import pandas as pd
    import os

    action_csv = "/tmp/action_train_index.csv"
    if not os.path.exists(action_csv):
        print(f"Converting {args.action_parquet} to CSV format...")
        df = pd.read_parquet(args.action_parquet)

        # Convert to format expected by LingoQADataset
        # LingoQADataset expects: image_path, question, answer
        records = []
        for _, row in df.iterrows():
            # Extract image path from 'images' field
            if isinstance(row['images'], list) and len(row['images']) > 0:
                image_path = row['images'][0].get('path', '') if isinstance(row['images'][0], dict) else str(row['images'][0])
            else:
                image_path = str(row['images'])

            records.append({
                'image_path': image_path,
                'question': row['question'],
                'answer': row['answer']
            })

        action_df = pd.DataFrame(records)
        action_df.to_csv(action_csv, index=False)
        print(f"✓ Created {action_csv} with {len(action_df)} samples")

    train_dataset = LingoQADataset(action_csv)
    print(f"Loaded Action dataset with {len(train_dataset)} samples")

    # Load base model with quantization
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    print(f"\nLoading base model: {args.model_id}")
    model = Qwen25VL.from_pretrained(
        args.model_id,
        device_map='auto',
        torch_dtype=torch.bfloat16,
        quantization_config=bnb
    )

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = prepare_model_for_kbit_training(model)

    # Initialize LoRA from checkpoint-400
    print(f"\nInitializing LoRA from Scenery checkpoint: {args.scenery_checkpoint}")

    # First create LoRA config (same as Scenery training)
    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                       'gate_proj', 'up_proj', 'down_proj',
                       'visual.merger.mlp.0', 'visual.merger.mlp.2'],
        task_type='CAUSAL_LM'
    )

    # Load checkpoint-400 weights as initialization
    try:
        print("Loading Scenery checkpoint weights...")
        model = PeftModel.from_pretrained(
            model,
            args.scenery_checkpoint,
            is_trainable=True  # Make trainable for Action training
        )
        print("✓ Successfully loaded checkpoint-400 weights as initialization")
    except Exception as e:
        print(f"Warning: Could not load checkpoint-400: {e}")
        print("Falling back to random LoRA initialization...")
        model = get_peft_model(model, peft_cfg)

    model.print_trainable_parameters()

    # Training arguments - SAME as Scenery training
    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bsz,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,  # Save every 200 steps
        save_total_limit=10,
        eval_strategy="no",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_steps=50,
        max_grad_norm=1.0,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=build_collator(processor),
        tokenizer=processor.tokenizer,
    )

    print(f"\nStarting Action adapter training...")
    print(f"Dataset size: {len(train_dataset)} samples")
    print(f"Epochs: {args.epochs}")
    print(f"Effective batch size: {args.bsz * args.grad_accum}")
    print(f"Learning rate: {args.lr}")

    try:
        if args.resume_from_checkpoint:
            print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
            trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        else:
            trainer.train()

        trainer.save_model(f"{args.out}/final")
        print(f'\n✓ Saved final Action adapter → {args.out}/final')

    except Exception as e:
        import traceback
        print(f"Training error: {e}")
        traceback.print_exc()

if __name__ == '__main__':
    main()
