import os
import torch
import numpy as np
import random
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    set_seed
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from dataset import Talk2CarRefSegDataset, Talk2CarCollator
from datetime import datetime
import argparse
import json
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not enabled. Use --use_wandb flag to enable logging.")

def setup_model_and_processor(model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"):
    """Initialize Qwen model with QLoRA configuration."""
    
    # BitsAndBytes configuration for 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )
    
    # Load processor
    processor = Qwen2_5_VLProcessor.from_pretrained(
        model_id,
        padding_side="left",  # Important for batch generation
        trust_remote_code=True
    )
    
    # Add padding token if not present
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    
    # Load model with quantization
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
    
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # LoRA configuration
    lora_config = LoraConfig(
        r=64,  # Higher rank for vision-language tasks
        lora_alpha=128,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            # Include vision encoder modules if available
            "vision_model.encoder.layers.*.self_attn.q_proj",
            "vision_model.encoder.layers.*.self_attn.k_proj",
            "vision_model.encoder.layers.*.self_attn.v_proj",
            "vision_model.encoder.layers.*.self_attn.out_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()
    
    # Print trainable parameters
    model.print_trainable_parameters()
    
    return model, processor

def setup_datasets(args):
    """Setup training and validation datasets."""
    
    # Dataset paths
    json_path = "~/test/vlm-autonomous-mobility/tasks/segmentation/Talk2car-Refseg/Talk2car-Refseg/dataloader/talk2car_w_rpn_no_duplicates.json"
    imgs_path = "~/Desktop/seminar/LingoQA/extracted/imgs"
    masks_path = "~/Desktop/seminar/LingoQA/extracted/val_masks_new"
    
    # Create datasets
    train_dataset = Talk2CarRefSegDataset(
        json_path=json_path,
        imgs_path=imgs_path,
        masks_path=masks_path,
        split='train',
        image_size=(448, 448) if args.resize_images else None,
        use_polygons=args.use_polygons
    )
    
    val_dataset = Talk2CarRefSegDataset(
        json_path=json_path,
        imgs_path=imgs_path,
        masks_path=masks_path,
        split='val',
        image_size=(448, 448) if args.resize_images else None,
        use_polygons=args.use_polygons
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    
    return train_dataset, val_dataset

class RefSegTrainer(Trainer):
    """Custom trainer with additional logging."""
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute loss with proper masking."""
        # Remove non-tensor items from inputs
        inputs = {k: v for k, v in inputs.items() if torch.is_tensor(v)}
        
        # Forward pass
        outputs = model(**inputs)
        loss = outputs.loss
        
        # Log additional metrics
        if self.state.global_step % self.args.logging_steps == 0:
            if self.args.local_rank <= 0:  # Only log from main process
                perplexity = torch.exp(loss).item()
                self.log({"perplexity": perplexity})
        
        return (loss, outputs) if return_outputs else loss

def set_reproducibility(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Set deterministic behavior for CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set seed for transformers
    set_seed(seed)
    
    print(f"Reproducibility set with seed: {seed}")

def main(args):
    # Set reproducibility
    set_reproducibility(args.seed)
    
    # Save configuration for reproducibility
    config_path = os.path.join(args.output_dir, "training_config.json")
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"Training configuration saved to {config_path}")
    
    # Initialize wandb
    if args.use_wandb:
        if WANDB_AVAILABLE:
            wandb.init(
                project="talk2car-refseg-qwen25",
                name=f"qwen25-refseg-seed{args.seed}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                config=vars(args)
            )
        else:
            print("Warning: wandb requested but not installed. Continuing without wandb.")
            args.use_wandb = False
    
    # Setup model and processor
    print("Loading model and processor...")
    model, processor = setup_model_and_processor(args.model_id)
    
    # Setup datasets
    print("Loading datasets...")
    train_dataset, val_dataset = setup_datasets(args)
    
    # Create data collator
    data_collator = Talk2CarCollator(
        processor=processor,
        max_length=args.max_length
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        learning_rate=args.learning_rate,
        fp16=False,
        bf16=True,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        report_to=["wandb"] if (args.use_wandb and WANDB_AVAILABLE) else ["none"],
        run_name=f"qwen25-refseg-seed{args.seed}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        seed=args.seed,
        data_seed=args.seed,
        max_grad_norm=args.max_grad_norm,
    )
    
    # Create trainer
    trainer = RefSegTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        processing_class=processor,  # Use processing_class instead of tokenizer
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save final model
    print("Saving final model...")
    trainer.save_model(os.path.join(args.output_dir, "final"))
    processor.save_pretrained(os.path.join(args.output_dir, "final"))
    
    # Merge LoRA weights for faster inference
    if args.merge_weights:
        print("Merging LoRA weights...")
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(
            os.path.join(args.output_dir, "merged"),
            safe_serialization=True
        )
        processor.save_pretrained(os.path.join(args.output_dir, "merged"))
    
    print("Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Qwen2.5-VL on Talk2Car-RefSeg dataset")
    
    # Model arguments
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct",
                        help="Hugging Face model ID")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/qwen-refseg",
                        help="Output directory for checkpoints")
    
    # Training arguments
    parser.add_argument("--num_epochs", type=int, default=5,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.03,
                        help="Warmup ratio for learning rate scheduler")
    parser.add_argument("--max_length", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="Maximum gradient norm for clipping")
    
    # Logging arguments
    parser.add_argument("--logging_steps", type=int, default=10,
                        help="Log every N steps")
    parser.add_argument("--eval_steps", type=int, default=200,
                        help="Evaluate every N steps")
    parser.add_argument("--save_steps", type=int, default=200,
                        help="Save checkpoint every N steps")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of dataloader workers")
    
    # Data arguments
    parser.add_argument("--resize_images", action="store_true",
                        help="Resize images to 448x448")
    parser.add_argument("--use_polygons", action="store_true",
                        help="Use polygon format instead of bounding boxes")
    
    # Reproducibility arguments
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    # Other arguments
    parser.add_argument("--use_wandb", action="store_true",
                        help="Use Weights & Biases for logging")
    parser.add_argument("--merge_weights", action="store_true",
                        help="Merge LoRA weights after training")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    main(args)