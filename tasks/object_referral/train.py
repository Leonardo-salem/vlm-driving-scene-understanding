#!/usr/bin/env python3
""" training"""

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
from transformers import EarlyStoppingCallback, TrainerCallback
from tasks.object_referral.dataset import collate_fn, extract_bbox_from_text, compute_iou
from tqdm import tqdm
import time

class MonitoringCallback(TrainerCallback):
    """ callback for monitoring training """
    
    def __init__(self):
        self.training_loss_history = []
        self.validation_iou_history = []
        self.last_alert_step = 0
        self.start_time = time.time()
        
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            # Monitor training loss
            if 'loss' in logs:
                loss = logs['loss']
                self.training_loss_history.append(loss)
                
                # Alert if loss is too low (overfitting)
                if loss < 0.01 and state.global_step > 100:
                    print(f"\ WARNING: Training loss very low ({loss:.4f}) - possible overfitting!")
                
                # Alert if loss is increasing
                if len(self.training_loss_history) > 10:
                    recent_avg = np.mean(self.training_loss_history[-10:])
                    older_avg = np.mean(self.training_loss_history[-20:-10])
                    if recent_avg > older_avg * 1.2:
                        print(f"\ WARNING: Training loss increasing! Recent: {recent_avg:.4f}, Older: {older_avg:.4f}")
            
            # Monitor validation IoU
            if 'eval_iou_50' in logs:
                iou = logs['eval_iou_50']
                self.validation_iou_history.append(iou)
                
                # Show progress
                hours_elapsed = (time.time() - self.start_time) / 3600
                print(f"\ Step {state.global_step}: Val IoU@50 = {iou:.4f} | Time: {hours_elapsed:.1f}h")
                
                # Alert if validation dropping
                if len(self.validation_iou_history) > 3:
                    if all(self.validation_iou_history[-i] < self.validation_iou_history[-i-1] 
                           for i in range(1, 4)):
                        print(f"\ WARNING: Validation IoU dropping for 3 consecutive evaluations!")
            
            # Regular status update every 100 steps
            if state.global_step % 100 == 0 and state.global_step > 0:
                print(f"\ Status Update - Step {state.global_step}")
                print(f"   Latest loss: {self.training_loss_history[-1]:.4f}" if self.training_loss_history else "")
                print(f"   Best Val IoU: {max(self.validation_iou_history):.4f}" if self.validation_iou_history else "")
                print(f"   Checkpoints saved: {len(list(Path(args.output_dir).glob('checkpoint-*')))}")

def main():
    """Realistic optimized training for 75% AP50 target"""
    
    # Create optimized config
    config = Talk2CarConfig.from_yaml()
    
    config.num_train_epochs = 8 
    config.lora_r = 64  
    config.lora_alpha = 128  
    config.per_device_train_batch_size = 2  
    config.gradient_accumulation_steps = 4  
    config.learning_rate = 5e-5  
    config.warmup_ratio = 0.1  
    config.weight_decay = 0.05  
    config.save_steps = 200 
    config.eval_steps = 200
    config.logging_steps = 20  
    config.save_total_limit = 50 
    config.output_dir = "./outputs/models/qwen25vl-talk2car-optimized"
    
    # Set random seed
    import random
    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    set_seed(42)
    
    # Setup model and data
    print("Setting up model and data...")
    model, processor = setup_model_and_processor(config)
    
    # Load datasets
    train_dataset = Talk2CarDataset(config, split="train", processor=processor)
    val_dataset = Talk2CarDataset(config, split="val", processor=processor)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Calculate total training steps
    steps_per_epoch = len(train_dataset) // (config.per_device_train_batch_size * config.gradient_accumulation_steps)
    total_steps = steps_per_epoch * config.num_train_epochs
    print(f"\ Training Plan:")
    print(f"   Steps per epoch: {steps_per_epoch}")
    print(f"   Total steps: {total_steps}")
    print(f"   Checkpoints will be saved at: {list(range(200, total_steps+1, 200))}")
    
    # Show optimization details
    print(f"\ Optimizations for 75% AP50:")
    print(f"   Learning rate: {config.learning_rate} (was 1e-3)")
    print(f"   LoRA rank: {config.lora_r} (was 32)")
    print(f"   Epochs: {config.num_train_epochs}")
    print(f"   Effective batch size: {config.per_device_train_batch_size * config.gradient_accumulation_steps}")
    
    # Initialize wandb
    wandb.init(
        project="talk2car-optimized",
        name=f"qwen25vl-realistic-lr{config.learning_rate}-r{config.lora_r}-e{config.num_train_epochs}",
        config=config.__dict__
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="iou_50",
        greater_is_better=True,
        push_to_hub=False,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        fp16=True,
        gradient_checkpointing=True,
        report_to="wandb",
        run_name=f"talk2car-realistic-{config.learning_rate}",
        save_safetensors=True,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        adam_epsilon=1e-8,
    )
    
    # Initialize trainer with monitoring
    trainer = Talk2CarTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda x: collate_fn(x, processor),
        callbacks=[
            MonitoringCallback(),
            EarlyStoppingCallback(early_stopping_patience=5, early_stopping_threshold=0.001)
        ]
    )
    
    # Check if resuming from checkpoint
    checkpoints = list(Path(config.output_dir).glob("checkpoint-*"))
    if checkpoints:
        latest_checkpoint = max(checkpoints, key=lambda x: int(x.name.split("-")[1]))
        print(f"\ Resuming from checkpoint: {latest_checkpoint}")
        resume_from_checkpoint = str(latest_checkpoint)
    else:
        print("\ Starting fresh training")
        resume_from_checkpoint = None
    
    # Train
    print("\n" + "="*60)
    print("STARTING OPTIMIZED TRAINING FOR 75% AP50")
    print("="*60)
    
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    
    # Save final model
    trainer.save_model()
    processor.save_pretrained(config.output_dir)
    
    print("\ Training complete!")
    print(f"Model saved to: {config.output_dir}")
    print("\nNext steps:")
    print("1. Test different checkpoints with test_optimized_checkpoints.py")
    print("2. Run inference on test set with best checkpoint")
    print("3. Expect 70-75% AP50 on test set!")
    
    wandb.finish()

if __name__ == "__main__":
    main()