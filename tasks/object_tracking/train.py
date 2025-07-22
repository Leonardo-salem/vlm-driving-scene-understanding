# tasks/object_tracking/train.py
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import torch
import gc
from torch.utils.data import DataLoader
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import numpy as np

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from tasks.object_tracking.utils import collate_fn, TrackingTrainer

def setup_model_and_processor(config):
    """Set up model with QLoRA if specified"""
    processor = AutoProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )
    
    if config.use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_id,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto"
        )
        
        # Apply LoRA
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            task_type=TaskType.CAUSAL_LM,
        )
        
        model = get_peft_model(model, lora_config)
        model.config.use_cache = False
        
        if config.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        
        print("Trainable parameters:")
        model.print_trainable_parameters()
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto"
        )
    
    return model, processor

def main():
    config = TrackingConfig.from_yaml()
    torch.cuda.empty_cache()
    
    print("Setting up model and processor...")
    model, processor = setup_model_and_processor(config)
    
    print("Loading datasets...")
    train_dataset = ReferKITTITrackingDataset(
        config=config,
        split='train',
        processor=processor
    )
    
    val_dataset = ReferKITTITrackingDataset(
        config=config,
        split='val',
        processor=processor
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    
    # Test one sample
    print("Testing dataset loading...")
    sample = train_dataset[0]
    print(f"Images: {len(sample['images'])}")
    print(f"Expression: {sample['expression']}")
    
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
        fp16=config.fp16,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        save_total_limit=config.save_total_limit,
        remove_unused_columns=False,
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=config.gradient_checkpointing,
        optim="adamw_torch_fused",
        lr_scheduler_type="cosine",
    )
    
    # Create trainer
    trainer = TrackingTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda batch: collate_fn(batch, processor),
        processing_class=processor,
    )
    
    # Train
    print("Starting training...")
    torch.cuda.empty_cache()
    gc.collect()
    
    # Check for checkpoint to resume
    checkpoint_path = None
    if os.path.exists(config.output_dir):
        checkpoints = [d for d in os.listdir(config.output_dir) if d.startswith('checkpoint-')]
        if checkpoints:
            checkpoint_path = os.path.join(config.output_dir, sorted(checkpoints)[-1])
            print(f"Found checkpoint: {checkpoint_path}")
    
    if checkpoint_path:
        trainer.train(resume_from_checkpoint=checkpoint_path)
    else:
        trainer.train()
    
    # Save
    trainer.save_model()
    print(f"Model saved to {config.output_dir}")

if __name__ == "__main__":
    main()
