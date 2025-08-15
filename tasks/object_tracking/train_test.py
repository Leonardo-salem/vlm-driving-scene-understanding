#!/usr/bin/env python3
"""Quick training test script - runs for only 20 steps to verify everything works"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import torch
import gc
from transformers import (
    Qwen2_5_VLProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset import ReferKITTITrackingDataset
from tasks.object_tracking.utils import collate_fn, TrackingTrainer

def main():
    # Load config
    config = TrackingConfig.from_yaml()
    
    # Override for quick test
    config.output_dir = "./outputs/models/qwen25vl-tracking-test"
    config.save_steps = 10
    config.eval_steps = 20
    config.logging_steps = 5
    
    print("Quick Training Test")
    print("=" * 50)
    print(f"Config:")
    print(f"  Model: {config.model_id}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  LoRA rank: {config.lora_r}")
    print(f"  Batch size: {config.per_device_train_batch_size}")
    print(f"  Num frames: {config.num_frames}")
    print()
    
    # Setup model and processor
    print("Loading processor...")
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )
    
    print("Loading model with QLoRA...")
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
    
    print("\nTrainable parameters:")
    model.print_trainable_parameters()
    
    # Load datasets
    print("\nLoading datasets...")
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
    
    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Val dataset: {len(val_dataset)} samples")
    
    # Test one sample
    print("\nTesting data loading...")
    sample = train_dataset[0]
    print(f"✓ Sample loaded successfully")
    print(f"  Expression: {sample['expression']}")
    print(f"  Images: {len(sample['images'])}")
    
    # Training arguments - SHORT test
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        max_steps=20,  # Only 20 steps for testing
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
        save_total_limit=1,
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
    
    # Train for 20 steps
    print("\n" + "="*50)
    print("Starting 20-step training test...")
    print("="*50)
    
    torch.cuda.empty_cache()
    gc.collect()
    
    trainer.train()
    
    print("\n" + "="*50)
    print("✓ Training test completed successfully!")
    print("="*50)
    print("\nIf loss is decreasing, the setup is working correctly.")
    print("You can now run the full training with: python tasks/object_tracking/train.py")

if __name__ == "__main__":
    main()
