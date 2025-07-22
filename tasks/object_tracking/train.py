import os
import sys
import gc

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor, 
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import numpy as np

# Import dataset
from datasets.qwen_tracking_dataset_fixed import ReferKITTITrackingDataset
from configs.tracking_config import TrackingConfig

def collate_fn(batch, processor):
    """Collate function for multi-frame tracking"""
    # Handle batch size 1 for now
    item = batch[0]
    
    images = item['images']
    messages = item['messages']
    
    # Apply chat template
    text = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=False
    )
    
    # Process with Qwen
    inputs = processor(
        text=[text],
        images=images,
        return_tensors="pt",
        padding=True
    )
    
    # Create labels
    labels = inputs["input_ids"].clone()
    
    # Find assistant response and only train on that
    text_str = processor.tokenizer.decode(inputs["input_ids"][0])
    
    # Find where the tracking output starts
    track_start = text_str.find('"track_id":')
    if track_start > 0:
        json_start = text_str.rfind('[', 0, track_start)
        if json_start > 0:
            prefix = text_str[:json_start]
            prefix_ids = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
            labels[0, :len(prefix_ids)] = -100
    
    inputs["labels"] = labels
    
    return inputs

def main():
    config = TrackingConfig()
    torch.cuda.empty_cache()
    
    print("Loading processor...")
    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )
    
    print("Loading model...")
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
            modules_to_save=["embed_tokens", "lm_head"],
        )
        
        model = get_peft_model(model, lora_config)
        model.config.use_cache = False
        print("Trainable parameters:")
        model.print_trainable_parameters()
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto"
        )
    
    print("Loading dataset...")
    train_dataset = ReferKITTITrackingDataset(
        data_root=config.data_root,
        split='train',
        num_frames=config.num_frames,
        processor=processor,
        kitti_images_root=config.kitti_images_root
    )
    
    print(f"Dataset size: {len(train_dataset)}")
   
    print("Loading validation dataset...")
    val_dataset = ReferKITTITrackingDataset(
       data_root=config.data_root,
       split='val',
       num_frames=config.num_frames,
       processor=processor,
       kitti_images_root=config.kitti_images_root)
    print(f"Validation dataset size: {len(val_dataset)}") 

    # Test one sample
    print("Testing dataset loading...")
    sample = train_dataset[0]
    print(f"Images: {len(sample['images'])}")
    print(f"Text: {sample['messages'][1]['content'][0]['text']}")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=0.01,
        fp16=config.fp16,
        bf16=config.bf16,
        tf32=True,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=3,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
        optim="adafactor",
        
    )
    
    # Create trainer
    trainer = Trainer(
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
    checkpoint_path = "./outputs/qwen_tracking_finetuned/checkpoint-2100"
    print(f"Resuming training from {checkpoint_path}")

    trainer.train(resume_from_checkpoint=checkpoint_path)
    
    # Save
    trainer.save_model()
    print(f"Model saved to {config.output_dir}")

if __name__ == "__main__":
    main()
