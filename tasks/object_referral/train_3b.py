"""
Training script for Qwen2.5-VL-3B on Talk2Car Object Referral task.
Same setup as 7B model for fair comparison in master thesis.
"""
import os
import time
import json
import random
import numpy as np
import torch
import wandb
from transformers import TrainingArguments, EarlyStoppingCallback

from tasks.object_referral.config import Talk2CarConfig
from tasks.object_referral.model import setup_model_and_processor
from tasks.object_referral.dataset import Talk2CarDataset, collate_fn
from tasks.object_referral.train import Talk2CarTrainer


def main():
    # Load config and override for 3B model
    config = Talk2CarConfig.from_yaml()
    config.model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    config.output_dir = "/extra-volume-300gb/models/qwen25vl-3b-talk2car"

    # Track training time
    start_time = time.time()

    # Set seed for reproducibility (same as 7B)
    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    set_seed(42)

    # Initialize wandb
    wandb.init(
        mode="disabled",
        project="talk2car-qwen25vl",
        name="qwen25vl-3b-instruct-qlora",
        config=config.__dict__
    )

    # Setup model and processor
    print("Loading Qwen2.5-VL-3B model and processor...")
    model, processor = setup_model_and_processor(config)

    # Load datasets
    print("Loading datasets...")
    train_dataset = Talk2CarDataset(config, split="train", processor=processor)
    val_dataset = Talk2CarDataset(config, split="val", processor=processor)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Training arguments (same as 7B)
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=8,  # Match 7B training (early stopping will stop when converged)
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=5e-05,
        warmup_steps=0,
        weight_decay=config.weight_decay,
        fp16=config.fp16,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        save_steps=200,
        eval_steps=200,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
        eval_strategy="steps",
        save_strategy="steps",
        remove_unused_columns=False,
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=config.gradient_checkpointing,
        optim="adamw_torch_fused",
        lr_scheduler_type="constant",
    )

    early_stopping_callback = EarlyStoppingCallback(early_stopping_patience=5)

    # Create trainer
    trainer = Talk2CarTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda batch: collate_fn(batch, processor),
        processing_class=processor,
        callbacks=[early_stopping_callback]
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Calculate training time
    training_time = time.time() - start_time

    # Save final model
    print("Saving model...")
    trainer.save_model()
    trainer.model.save_pretrained(config.output_dir + "/final_model")

    # Final evaluation
    print("Running final evaluation...")
    metrics = trainer.evaluate()
    metrics["training_time_seconds"] = training_time
    metrics["training_time_minutes"] = training_time / 60

    print(f"\n{'='*50}")
    print("FINAL RESULTS - Qwen2.5-VL-3B")
    print(f"{'='*50}")
    print(f"AP50: {metrics.get('eval_iou_50', 0)*100:.2f}%")
    print(f"Training time: {training_time/60:.2f} minutes")
    print(f"{'='*50}\n")

    # Save metrics to file for comparison
    with open(f"{config.output_dir}/final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    wandb.finish()


if __name__ == "__main__":
    main()
