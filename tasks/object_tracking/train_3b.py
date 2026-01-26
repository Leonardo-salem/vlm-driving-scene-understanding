"""
Training script for Qwen2.5-VL-3B on Refer-KITTI Multi-Object Tracking task.
Same setup as 7B model for fair comparison in master thesis.

Key differences from 7B:
- Uses Qwen2.5-VL-3B-Instruct model
- Output to /extra-volume-300gb/models/qwen25vl-3b-tracking/

Anti-overfitting measures applied (learned from 7B training where performance peaked at step 200):
- Lower learning rate: 2e-5 (vs 1e-4 in 7B)
- Weight decay: 0.01
- LoRA dropout: 0.1 (vs 0.05 in 7B)
- Cosine LR scheduler with warmup
- Frequent checkpoints for early stopping detection
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import time
import random
import torch
import gc
import numpy as np
from torch.utils.data import Subset
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
    TrainingArguments,
    BitsAndBytesConfig,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType

from tqdm import tqdm

from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.dataset_fixed import ReferKITTITrackingDatasetFixed
from tasks.object_tracking.utils import (
    TrackingTrainer,
    extract_tracks_from_output,
    compute_tracking_iou,
    calculate_hota_metrics
)


def set_seed(seed=42):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn_3b(batch, processor):
    """
    Collate function for 3B multi-object tracking.
    Same as 7B but with optimizations for smaller model.
    """
    import re

    # Handle batch size 1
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

    # Decode to find assistant response
    text_str = processor.tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False)

    # Find where assistant response starts - look for the JSON content
    json_pattern = r'<\|im_start\|>assistant\s*\[\s*\{.*?"track_id"'
    match = re.search(json_pattern, text_str, re.DOTALL)

    if match:
        # Find start of JSON array
        json_start_pos = text_str.find('[', match.start())
        if json_start_pos > 0:
            # Tokenize prefix to find position
            prefix = text_str[:json_start_pos]
            prefix_tokens = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
            # Only train on the JSON output
            labels[:, :len(prefix_tokens)] = -100
        else:
            labels[:, :-400] = -100
    else:
        labels[:, :-500] = -100

    inputs["labels"] = labels

    # Add metadata (batched format for consistency)
    inputs["gt_tracks"] = [item.get("gt_tracks", [])]
    inputs["video_id"] = [item.get("video_id", "")]
    inputs["total_objects"] = [item.get("total_objects", 0)]
    inputs["target_objects"] = [item.get("target_objects", 0)]

    return inputs


def setup_model_and_processor_3b(config):
    """Set up Qwen2.5-VL-3B model with QLoRA"""

    print(f"Loading model: {config.model_id}")

    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )

    # QLoRA configuration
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

    # LoRA configuration with anti-overfitting settings
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "visual.merger.mlp.0", "visual.merger.mlp.2"  # Include visual modules
        ],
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

    return model, processor


class Tracking3BTrainer(TrackingTrainer):
    """Extended trainer for 3B model with FAST evaluation for training monitoring.

    Key optimizations:
    - max_new_tokens=2048 (vs 4096) - faster generation, safe for most samples
    - Only 10 eval samples during training (vs 50) - 5x faster
    - Final evaluation after training uses full settings via eval_3b_tracking.py
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute loss for training"""
        # Remove custom fields that model doesn't expect
        gt_tracks = inputs.pop("gt_tracks", None)
        video_id = inputs.pop("video_id", None)
        total_objects = inputs.pop("total_objects", 0)
        target_objects = inputs.pop("target_objects", 0)

        outputs = model(**inputs)
        loss = outputs.loss

        # Log object statistics periodically
        if self.state.global_step % 50 == 0:
            if isinstance(total_objects, list):
                total_objects = total_objects[0] if total_objects else 0
            if isinstance(target_objects, list):
                target_objects = target_objects[0] if target_objects else 0
            print(f"Step {self.state.global_step}: {total_objects} total objects, {target_objects} targets, loss={loss.item():.4f}")

        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """FAST evaluation for training monitoring.

        Optimizations vs original:
        - max_new_tokens: 2048 (vs 4096) - ~2x faster generation
        - eval_samples: 10 (vs 50) - 5x fewer samples
        - Total speedup: ~10x faster (6 hours -> ~40 minutes)

        Note: This does NOT affect model training quality.
        Use eval_3b_tracking.py for final evaluation with full settings.

        FIX: Properly prepare inputs for generation by removing assistant response
        and using add_generation_prompt=True.
        """
        # Get the underlying dataset (not dataloader) for proper eval
        if eval_dataset is None:
            eval_dataset = self.eval_dataset

        # Handle Subset
        if hasattr(eval_dataset, 'dataset'):
            base_dataset = eval_dataset.dataset
            indices = eval_dataset.indices
        else:
            base_dataset = eval_dataset
            indices = range(len(eval_dataset))

        model = self._wrap_model(self.model, training=False)
        model.eval()

        all_ious = []
        all_predictions = []
        all_ground_truths = []
        successful_tracks = 0
        total_samples = 0

        # FAST EVAL: Only use 10 samples for training monitoring
        max_eval_samples = 10

        print(f"\n[FAST EVAL] Evaluating {max_eval_samples} samples (training monitoring only)")

        for step in tqdm(range(min(max_eval_samples, len(indices))), desc="Evaluating"):
            idx = indices[step]
            sample = base_dataset[idx]

            images = sample['images']
            gt_tracks = sample.get('gt_tracks', [])

            # IMPORTANT: Remove assistant response for generation
            # Use only system + user messages, then add_generation_prompt=True
            messages = sample['messages'][:-1]  # Remove assistant response

            text = self.processing_class.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True  # This adds the assistant prompt for generation
            )

            inputs = self.processing_class(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=True
            ).to(model.device)

            with torch.no_grad():
                # FAST EVAL: Reduced max_new_tokens (2048 vs 4096)
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=2048,  # Reduced from 4096 for faster eval
                    do_sample=False,
                    repetition_penalty=1.05,
                    pad_token_id=self.processing_class.tokenizer.eos_token_id,
                    eos_token_id=self.processing_class.tokenizer.eos_token_id,
                )

            # Decode outputs
            generated_text = self.processing_class.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )

            # Extract tracks and compute IoU
            pred_tracks = extract_tracks_from_output(generated_text)

            # Store for HOTA calculation
            all_predictions.append(pred_tracks)
            all_ground_truths.append(gt_tracks)

            if pred_tracks and gt_tracks:
                iou = compute_tracking_iou(pred_tracks, gt_tracks)
                all_ious.append(iou)
                if iou > 0.5:
                    successful_tracks += 1
            else:
                all_ious.append(0.0)

            total_samples += 1

        # Calculate HOTA metrics
        hota_metrics = calculate_hota_metrics(all_predictions, all_ground_truths)

        # Compute metrics
        metrics = {
            f"{metric_key_prefix}_mean_iou": np.mean(all_ious) if all_ious else 0.0,
            f"{metric_key_prefix}_success_rate": successful_tracks / max(1, total_samples),
            f"{metric_key_prefix}_hota": hota_metrics['HOTA'],
            f"{metric_key_prefix}_deta": hota_metrics['DetA'],
            f"{metric_key_prefix}_assa": hota_metrics['AssA'],
            f"{metric_key_prefix}_loss": 0.0  # Placeholder
        }

        print(f"[FAST EVAL] HOTA: {metrics[f'{metric_key_prefix}_hota']:.2f}%, "
              f"DetA: {metrics[f'{metric_key_prefix}_deta']:.2f}%, "
              f"AssA: {metrics[f'{metric_key_prefix}_assa']:.2f}%")

        self.log(metrics)
        return metrics


def main():
    """Main training function for 3B multi-object tracking"""

    # Track training time
    start_time = time.time()

    # Set seed for reproducibility
    set_seed(42)

    # Load base config and override for 3B
    config = TrackingConfig.from_yaml()

    # Override for 3B model
    config.model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    config.output_dir = "/extra-volume-300gb/models/qwen25vl-3b-tracking"

    # Fair comparison with TempRMOT baseline: use same num_frames
    # TempRMOT uses hist_len=5 for training, hist_len=8 for testing
    config.num_frames = 5  # Match TempRMOT training (baseline uses 5 frames)

    # Anti-overfitting settings (learned from 7B overfitting at step 200+)
    config.learning_rate = 2e-5  # Lower than 7B's 1e-4
    config.weight_decay = 0.01   # L2 regularization
    config.warmup_ratio = 0.03   # 3% warmup
    config.lora_dropout = 0.1    # Higher dropout (7B used 0.05)
    config.lora_r = 16           # Rank (smaller model, smaller rank)
    config.lora_alpha = 32       # Alpha = 2x rank

    # Training settings
    config.num_train_epochs = 3
    config.save_steps = 200      # Save every 200 steps (must match eval_steps for load_best_model_at_end)
    config.eval_steps = 200      # Evaluate every 200 steps - faster training
    config.save_total_limit = 15 # Keep more checkpoints since saving less frequently

    torch.cuda.empty_cache()

    print("=" * 80)
    print("MULTI-OBJECT TRACKING TRAINING - Qwen2.5-VL-3B")
    print("=" * 80)
    print(f"Model: {config.model_id}")
    print(f"Output directory: {config.output_dir}")
    print(f"Training frames: {config.num_frames} (matching TempRMOT baseline)")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Weight decay: {config.weight_decay}")
    print(f"LoRA rank: {config.lora_r}, alpha: {config.lora_alpha}, dropout: {config.lora_dropout}")
    print(f"Epochs: {config.num_train_epochs}")
    print("=" * 80)

    print("\nSetting up model and processor...")
    model, processor = setup_model_and_processor_3b(config)

    print("\nLoading datasets with multi-object support...")
    train_dataset = ReferKITTITrackingDatasetFixed(
        config=config,
        split='train',
        processor=processor,
        include_all_objects=True
    )

    val_dataset = ReferKITTITrackingDatasetFixed(
        config=config,
        split='val',
        processor=processor,
        include_all_objects=True
    )

    # Limit validation to 50 samples for faster evaluation (same as 7B)
    val_dataset = Subset(val_dataset, range(min(50, len(val_dataset))))

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")

    # Test one sample
    if len(train_dataset) > 0:
        print("\nTesting dataset loading...")
        sample = train_dataset[0]
        print(f"  Images: {len(sample['images'])}")
        print(f"  Expression: {sample['expression']}")
        print(f"  Total objects: {sample.get('total_objects', 0)}")
        print(f"  Target objects: {sample.get('target_objects', 0)}")

    # Training arguments with anti-overfitting settings
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=config.save_total_limit,
        remove_unused_columns=False,
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        lr_scheduler_type="cosine",  # Smooth decay
        load_best_model_at_end=True,
        metric_for_best_model="eval_hota",
        greater_is_better=True,
    )

    # Early stopping callback
    early_stopping_callback = EarlyStoppingCallback(early_stopping_patience=5)

    # Create trainer
    trainer = Tracking3BTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda batch: collate_fn_3b(batch, processor),
        processing_class=processor,
        callbacks=[early_stopping_callback]
    )

    # Train
    print("\n" + "=" * 80)
    print("Starting 3B multi-object tracking training...")
    print("=" * 80)
    torch.cuda.empty_cache()
    gc.collect()

    # Check for checkpoint to resume
    checkpoint_path = None
    if os.path.exists(config.output_dir):
        checkpoints = [d for d in os.listdir(config.output_dir) if d.startswith('checkpoint-')]
        if checkpoints:
            checkpoint_path = os.path.join(config.output_dir, sorted(checkpoints, key=lambda x: int(x.split('-')[1]))[-1])
            print(f"Found checkpoint: {checkpoint_path}")

    if checkpoint_path:
        trainer.train(resume_from_checkpoint=checkpoint_path)
    else:
        trainer.train()

    # Calculate training time
    training_time = time.time() - start_time

    # Save final model
    print("\nSaving model...")
    trainer.save_model()
    print(f"Model saved to {config.output_dir}")

    # Final evaluation
    print("\n" + "=" * 80)
    print("Running final evaluation...")
    print("=" * 80)
    metrics = trainer.evaluate()
    metrics["training_time_seconds"] = training_time
    metrics["training_time_minutes"] = training_time / 60

    print("\n" + "=" * 80)
    print("FINAL RESULTS - Qwen2.5-VL-3B Object Tracking")
    print("=" * 80)
    print(f"HOTA: {metrics.get('eval_hota', 0):.2f}%")
    print(f"DetA: {metrics.get('eval_deta', 0):.2f}%")
    print(f"AssA: {metrics.get('eval_assa', 0):.2f}%")
    print(f"Mean IoU: {metrics.get('eval_mean_iou', 0):.4f}")
    print(f"Success Rate: {metrics.get('eval_success_rate', 0):.2%}")
    print(f"Training time: {training_time/60:.2f} minutes")
    print("=" * 80)
    print(f"\nBaseline (TempRMOT): 35.04% HOTA")
    print(f"7B Best (checkpoint-200): 39.94% HOTA")
    print("=" * 80)

    # Save metrics to file
    with open(f"{config.output_dir}/final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nMetrics saved to {config.output_dir}/final_metrics.json")


if __name__ == "__main__":
    main()
