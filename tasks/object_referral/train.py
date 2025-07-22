import os
import yaml
from pathlib import Path
import torch
from transformers import TrainingArguments, Trainer
from tasks.object_referral.dataset import Talk2CarDataset
from tasks.object_referral.model import setup_model_and_processor

def main():
    """Main training function"""
    # Configuration
    config = Talk2CarConfig(
        nuscenes_root="/path/to/nuscenes",  # Only needed if use_slim=False
        talk2car_root=os.environ.get('TALK2CAR_PATH', '/home/ubuntu/vlm_autonomous_mobility/data_talk2car'),  # Path to Talk2Car repo
        
        use_slim=True,  # Use Talk2CarSlim for easier setup
        output_dir="./qwen25vl-talk2car-qlora",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-5,
        use_qlora=True,
        gradient_checkpointing=True
    )
    
    # Initialize wandb for experiment tracking
    wandb.init(
        mode="disabled",
        project="talk2car-qwen25vl",
        name=f"qwen25vl-{config.model_id.split('/')[-1]}-qlora",
        config=config.__dict__
    )
    
    # Setup model and processor
    print("Loading model and processor...")
    model, processor = setup_model_and_processor(config)
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = Talk2CarDataset(config, split="train", processor=processor)
    val_dataset = Talk2CarDataset(config, split="val", processor=processor)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=1e-3,  # Set directly, don't use config
        warmup_steps=0,
        # warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        fp16=config.fp16,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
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
        lr_scheduler_type="constant",  # Change from "cosine" to "constant"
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
    
    # Save final model
    print("Saving model...")
    trainer.save_model()
    trainer.model.save_pretrained(config.output_dir + "/final_model")  # Save LoRA adapter
    
    # Final evaluation
    print("Running final evaluation...")
    metrics = trainer.evaluate()
    print(f"Final metrics: {metrics}")
    
    wandb.finish()



class Talk2CarTrainer(Trainer):
    """Custom trainer with Talk2Car evaluation metrics"""
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute loss for training"""
        # Remove custom fields that model doesn't expect
        command_tokens = inputs.pop("command_tokens", None)
        ground_truth_bboxes = inputs.pop("ground_truth_bboxes", None)
        
        outputs = model(**inputs)
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Custom evaluation with IoU metric"""
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        
        model = self._wrap_model(self.model, training=False)
        model.eval()
        
        all_ious = []
        all_predictions = {}
        
        for step, inputs in enumerate(tqdm(eval_dataloader, desc="Evaluating")):
            command_tokens = inputs.pop("command_tokens")
            ground_truth_bboxes = inputs.pop("ground_truth_bboxes").cpu().numpy()
            
            with torch.no_grad():
                # Generate predictions
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False
                )
            
            # Decode outputs
            decoded_outputs = self.tokenizer.batch_decode(
                outputs[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )
            
            # Extract bboxes and compute IoU
            for i, (output_text, gt_bbox, cmd_token) in enumerate(
                zip(decoded_outputs, ground_truth_bboxes, command_tokens)
            ):
                pred_bbox = extract_bbox_from_text(output_text)
                
                if pred_bbox:
                    iou = compute_iou(pred_bbox, gt_bbox.tolist())
                    all_ious.append(iou)
                    all_predictions[cmd_token] = pred_bbox
                else:
                    all_ious.append(0.0)
                    all_predictions[cmd_token] = [0, 0, 0, 0]
        
        # Compute metrics
        metrics = {
            f"{metric_key_prefix}_iou_50": sum(iou >= 0.5 for iou in all_ious) / len(all_ious),
            f"{metric_key_prefix}_mean_iou": np.mean(all_ious),
            f"{metric_key_prefix}_loss": self.state.best_metric if hasattr(self.state, 'best_metric') else 0
        }
        
        # Save predictions
        with open(f"{self.args.output_dir}/predictions_{metric_key_prefix}.json", "w") as f:
            json.dump(all_predictions, f)
        
        self.log(metrics)
        return metrics

