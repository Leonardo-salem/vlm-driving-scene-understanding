import os
import sys
import wandb
import yaml
from pathlib import Path
import torch
from transformers import TrainingArguments, Trainer
from tasks.object_referral.dataset import Talk2CarDataset
from tasks.object_referral.model import setup_model_and_processor
from tasks.object_referral.config import Talk2CarConfig
from tasks.object_referral.train_original import Talk2CarTrainer

import json
import numpy as np
from transformers import EarlyStoppingCallback
from tasks.object_referral.dataset import collate_fn, extract_bbox_from_text, compute_iou
from tqdm import tqdm

def main():
    """Continue training from checkpoint-400 with fixed evaluation"""
    print("="*80)
    print("CONTINUING TRAINING FROM CHECKPOINT-400")
    print("Current Performance: 61.31% AP@50")
    print("Target: 77% AP@50")
    print("="*80)

    # Configuration
    config = Talk2CarConfig.from_yaml()

    # Override some settings for continuation
    config.num_train_epochs = 3  # Train for 3 more epochs
    config.output_dir = "/home/ubuntu/vlm-autonomous-mobility/outputs/models/qwen25vl-talk2car-continued"

    # Set random seed for reproducibility
    import random

    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    set_seed(42)

    # Initialize wandb for experiment tracking
    wandb.init(
        mode="disabled",
        project="talk2car-qwen25vl-continued",
        name=f"qwen25vl-continued-from-61pct",
        config=config.__dict__
    )

    # Setup model and processor
    print("Loading model and processor...")
    model, processor = setup_model_and_processor(config)

    # Load the checkpoint
    checkpoint_path = "/home/ubuntu/vlm-autonomous-mobility/outputs/models/qwen25vl-talk2car-optimized-broken-backup/checkpoint-400"
    print(f"Loading checkpoint from: {checkpoint_path}")

    from peft import PeftModel
    model = PeftModel.from_pretrained(model, checkpoint_path)
    print("Checkpoint loaded successfully!")

    # Load datasets
    print("Loading datasets...")
    train_dataset = Talk2CarDataset(config, split="train", processor=processor)
    val_dataset = Talk2CarDataset(config, split="val", processor=processor)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Training arguments - adjusted for continuation
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=2e-5,  # Reduced learning rate for fine-tuning
        warmup_steps=0,
        weight_decay=config.weight_decay,
        fp16=config.fp16,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        save_steps=200,  # Save every 200 steps
        eval_steps=200,  # Evaluate every 200 steps
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_iou_50",
        greater_is_better=True,
        eval_strategy="steps",
        save_strategy="steps",
        remove_unused_columns=False,
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=config.gradient_checkpointing,
        optim="adamw_torch_fused",
        lr_scheduler_type="cosine",
    )

    early_stopping_callback = EarlyStoppingCallback(early_stopping_patience=3)

    # Create trainer with fixed evaluation
    trainer = Talk2CarTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda batch: collate_fn(batch, processor),
        processing_class=processor,
        tokenizer=processor,  # Pass processor as tokenizer for evaluation
        callbacks=[early_stopping_callback]
    )

    # Continue training
    print("Starting continued training...")
    print("This should take us from 61% to ~77% AP@50")
    trainer.train()

    # Save final model
    print("Saving model...")
    trainer.save_model()
    trainer.model.save_pretrained(config.output_dir + "/final_model")  # Save LoRA adapter

    # Final evaluation
    print("Running final evaluation...")
    metrics = trainer.evaluate()
    print(f"Final metrics: {metrics}")

    # Save metrics
    with open(f"{config.output_dir}/final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("="*80)
    print("TRAINING COMPLETED!")
    print(f"Final AP@50: {metrics.get('eval_iou_50', 0)*100:.2f}%")
    print("="*80)

    wandb.finish()


if __name__ == "__main__":
    main()