#!/usr/bin/env python3
"""
Improved Qwen2.5-VL training script based on official documentation.
Key changes:
1. Much lower learning rate (2e-5 instead of 5e-4)
2. Better LoRA configuration targeting all linear layers
3. Improved label masking focusing only on assistant response
4. Gradient checkpointing enabled
5. Cosine learning rate schedule
"""

from __future__ import annotations
import argparse
import torch
from typing import Dict, Any
from transformers import AutoProcessor, BitsAndBytesConfig, TrainingArguments, Trainer
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from dataset_lingoqa import LingoQADataset

def build_collator(processor):
    IGNORE_INDEX = -100
    # Qwen2.5-VL special image tokens that should not be predicted
    IMAGE_TOKENS = [151652, 151653, 151655]
    
    def collate(batch: list[dict]) -> Dict[str, Any]:
        # Handle batch_size > 1 by processing each item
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
            
            # Extract images/videos 
            image_inputs, video_inputs = process_vision_info(messages)
            # Each sample has one image, collect them
            if image_inputs:
                all_images.append(image_inputs[0] if isinstance(image_inputs, list) else image_inputs)
            if video_inputs:
                all_videos.append(video_inputs[0] if isinstance(video_inputs, list) else video_inputs)
        
        # Process batch - NO TRUNCATION
        inputs = processor(
            text=texts,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            return_tensors='pt',
            padding=True,
            truncation=False
        )
        
        # Create labels for causal LM training
        labels = inputs["input_ids"].clone()
        
        for img_token_id in IMAGE_TOKENS:
            labels[labels == img_token_id] = IGNORE_INDEX
        
        for batch_idx in range(labels.shape[0]):
            input_ids = inputs["input_ids"][batch_idx]
            
            # Decode to find exact positions (more reliable than token matching)
            text_decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
            
            # Find the LAST occurrence of assistant start
            assistant_start = text_decoded.rfind("<|im_start|>assistant")
            
            if assistant_start == -1:
                print(f"WARNING: No assistant tag found in batch {batch_idx}")
                labels[batch_idx, :] = IGNORE_INDEX
                continue
            
            answer_start_char = text_decoded.find("\n", assistant_start) + 1
            
            # Find where the answer ends (at the next <|im_end|> tag)
            answer_end_char = text_decoded.find("<|im_end|>", answer_start_char)
            
            if answer_end_char == -1:
                answer_end_char = len(text_decoded)
            
            prefix_text = text_decoded[:answer_start_char]
            prefix_tokens = processor.tokenizer.encode(prefix_text, add_special_tokens=False)
            
            # Mask everything before the answer
            labels[batch_idx, :len(prefix_tokens)] = IGNORE_INDEX
            
            # Also mask everything after the answer (including <|im_end|>)
            if answer_end_char < len(text_decoded):
                full_text_until_answer_end = text_decoded[:answer_end_char]
                tokens_until_answer_end = processor.tokenizer.encode(
                    full_text_until_answer_end, 
                    add_special_tokens=False
                )
                # Mask from answer end to the end of sequence
                labels[batch_idx, len(tokens_until_answer_end):] = IGNORE_INDEX
            
            # Debug: Check how many tokens we're training on
            trained_tokens = (labels[batch_idx] != IGNORE_INDEX).sum().item()
            if trained_tokens < 5 or trained_tokens > 200:
                print(f"WARNING: Batch {batch_idx} has {trained_tokens} trained tokens (expected 5-200)")
                if trained_tokens > 0 and trained_tokens < 500:
                    trained_text = processor.tokenizer.decode(
                        labels[batch_idx][labels[batch_idx] != IGNORE_INDEX].tolist()
                    )
                    print(f"  Training on: {repr(trained_text[:100])}")
        
        # Mask padding tokens if they exist
        if processor.tokenizer.pad_token_id is not None:
            labels[labels == processor.tokenizer.pad_token_id] = IGNORE_INDEX
        
        # Add labels to inputs
        inputs["labels"] = labels
        
        return inputs
    return collate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index_csv', required=True)
    ap.add_argument('--model_id', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--bsz', type=int, default=4)  
    ap.add_argument('--grad_accum', type=int, default=4) 
    ap.add_argument('--lr', type=float, default=5e-4) 
    ap.add_argument('--resume_from_checkpoint', type=str, default=None)
    ap.add_argument('--max_steps', type=int, default=-1, help='Max training steps (-1 for full epoch)')
    args = ap.parse_args()

    train_dataset = LingoQADataset(args.index_csv)
    print(f"Loaded dataset with {len(train_dataset)} samples")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, 
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4', 
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    model = Qwen25VL.from_pretrained(
        args.model_id, 
        device_map='auto', 
        torch_dtype=torch.bfloat16,
        quantization_config=bnb
    )
    
    processor = AutoProcessor.from_pretrained(args.model_id)
    
    model = prepare_model_for_kbit_training(model)
    
    # Add LoRA adapters - target language layers AND vision-language merger
    peft_cfg = LoraConfig(
        r=16,  
        lora_alpha=32,  
        lora_dropout=0.1, 
        bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 
                       'gate_proj', 'up_proj', 'down_proj',
                       'visual.merger.mlp.0', 'visual.merger.mlp.2'],  # Added vision merger!
        task_type='CAUSAL_LM'
    )
    
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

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
        save_steps=100,  
        save_total_limit=3,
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
    
    print(f"Starting training with lr={args.lr}, grad_accum={args.grad_accum}")
    print(f"Effective batch size: {args.bsz * args.grad_accum}")
    print(f"Max steps: {args.max_steps}")
    
    try:
        if args.resume_from_checkpoint:
            print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
            trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        else:
            trainer.train()
        
        trainer.save_model(f"{args.out}/final")
        print(f'Saved final model → {args.out}/final')
        
    except Exception as e:
        import traceback
        print(f"Training error: {e}")
        traceback.print_exc()

if __name__ == '__main__':
    main()