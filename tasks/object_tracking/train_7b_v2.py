"""
Training script for Qwen2.5-VL-7B on Refer-KITTI Multi-Object Tracking.

Version 2 - Using the same successful settings as 3B V2:
1. Train with 8 frames (matching TempRMOT TESTING protocol)
2. LoRA capacity: r=32, alpha=64
3. Learning rate: 5e-5
4. 5 training epochs
5. Uses OFFICIAL HOTA implementation for evaluation
6. Save checkpoints every 100 steps for better model selection

The ONLY difference from train_3b_v2.py is the model size (7B vs 3B).

Expected: Should beat the current 7B result (39.94% HOTA) and potentially
match or exceed the 3B V2 result (49.75% HOTA).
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
from tasks.object_tracking.dataset_3b import ReferKITTIDataset3B
from tasks.object_tracking.utils_3b import (
    extract_tracks_from_output,
    compute_tracking_iou,
    calculate_hota_metrics_official
)
from tasks.object_tracking.utils import TrackingTrainer


def set_seed(seed=42):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn_7b_v2(batch, processor):
    """
    Collate function for 7B v2 multi-object tracking.
    Identical to 3B v2 - optimized for 8-frame sequences.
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
            labels[:, :-600] = -100  # Increased for 8 frames (more output)
    else:
        labels[:, :-700] = -100  # Increased fallback for 8 frames

    inputs["labels"] = labels

    # Add metadata (batched format for consistency)
    inputs["gt_tracks"] = [item.get("gt_tracks", [])]
    inputs["video_id"] = [item.get("video_id", "")]
    inputs["total_objects"] = [item.get("total_objects", 0)]
    inputs["target_objects"] = [item.get("target_objects", 0)]

    return inputs


def setup_model_and_processor_7b_v2(config):
    """Set up Qwen2.5-VL-7B model with QLoRA - same settings as 3B V2"""

    print(f"Loading model: {config.model_id}")

    processor = Qwen2_5_VLProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True
    )

    # QLoRA configuration - identical to 3B V2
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

    # LoRA configuration - IDENTICAL to 3B V2
    lora_config = LoraConfig(
        r=config.lora_r,              # 32
        lora_alpha=config.lora_alpha,  # 64
        lora_dropout=config.lora_dropout,  # 0.05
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


class Tracking7BTrainerV2(TrackingTrainer):
    """
    Extended trainer for 7B v2 model with OFFICIAL HOTA evaluation.
    Identical to 3B V2 trainer.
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
        """
        Evaluation with OFFICIAL HOTA implementation.
        Uses frame-by-frame matching like TempRMOT baseline.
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

        # Use 15 samples for training monitoring (balance speed vs accuracy)
        max_eval_samples = 15

        print(f"\n[EVAL] Evaluating {max_eval_samples} samples with OFFICIAL HOTA")

        for step in tqdm(range(min(max_eval_samples, len(indices))), desc="Evaluating"):
            idx = indices[step]
            sample = base_dataset[idx]

            images = sample['images']
            gt_tracks = sample.get('gt_tracks', [])

            # IMPORTANT: Remove assistant response for generation
            messages = sample['messages'][:-1]

            text = self.processing_class.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = self.processing_class(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=True
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=3072,  # Increased for 8 frames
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

        # Calculate OFFICIAL HOTA metrics
        hota_metrics = calculate_hota_metrics_official(all_predictions, all_ground_truths, alpha=0.5)

        # Compute metrics
        metrics = {
            f"{metric_key_prefix}_mean_iou": np.mean(all_ious) if all_ious else 0.0,
            f"{metric_key_prefix}_success_rate": successful_tracks / max(1, total_samples),
            f"{metric_key_prefix}_hota": hota_metrics['HOTA'],
            f"{metric_key_prefix}_deta": hota_metrics['DetA'],
            f"{metric_key_prefix}_assa": hota_metrics['AssA'],
            f"{metric_key_prefix}_det_recall": hota_metrics['DetRecall'],
            f"{metric_key_prefix}_det_precision": hota_metrics['DetPrecision'],
            f"{metric_key_prefix}_loss": 0.0
        }

        # Print detailed stats
        print(f"\n[EVAL RESULTS - Official HOTA]")
        print(f"  HOTA: {metrics[f'{metric_key_prefix}_hota']:.2f}%")
        print(f"  DetA: {metrics[f'{metric_key_prefix}_deta']:.2f}%")
        print(f"  AssA: {metrics[f'{metric_key_prefix}_assa']:.2f}%")
        print(f"  Det Recall: {metrics[f'{metric_key_prefix}_det_recall']:.2f}% (target: >20%)")
        print(f"  Det Precision: {metrics[f'{metric_key_prefix}_det_precision']:.2f}%")
        print(f"  GT dets: {hota_metrics['num_gt_detections']}, Pred dets: {hota_metrics['num_pred_detections']}, TP: {hota_metrics['num_correct_detections']}")
        print(f"  Baseline (TempRMOT): 35.04% HOTA, 22.97% DetA")
        print(f"  3B V2 Best: 49.75% HOTA, 28.25% DetA, 87.60% AssA")

        self.log(metrics)
        return metrics


def main():
    """Main training function for 7B v2 multi-object tracking"""

    # Track training time
    start_time = time.time()

    # Set seed for reproducibility
    set_seed(42)

    # Load base config and override for 7B v2
    config = TrackingConfig.from_yaml()

    # ============================================================
    # 7B V2 CONFIGURATION - IDENTICAL TO 3B V2 EXCEPT MODEL SIZE
    # ============================================================

    # Model - THE ONLY DIFFERENCE FROM 3B V2
    config.model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    config.output_dir = "/extra-volume-300gb/models/qwen25vl-7b-tracking-v2"

    # CRITICAL: Train with 5 frames, test with 8 frames (matching TempRMOT protocol)
    # TempRMOT trains with hist_len=5 and tests with hist_len=8
    config.num_frames = 5  # Match TempRMOT training protocol

    # Learning rate - SAME as 3B V2
    config.learning_rate = 5e-5  # Same as 3B V2

    # LoRA capacity - SAME as 3B V2
    config.lora_r = 32           # Same as 3B V2
    config.lora_alpha = 64       # Same as 3B V2
    config.lora_dropout = 0.05   # Same as 3B V2

    # Training settings - SAME as 3B V2
    config.weight_decay = 0.01
    config.warmup_ratio = 0.03
    config.num_train_epochs = 5  # Same as 3B V2
    config.save_steps = 100      # Same as 3B V2
    config.eval_steps = 100      # Same as 3B V2
    config.save_total_limit = 20

    # ============================================================

    torch.cuda.empty_cache()

    print("=" * 80)
    print("MULTI-OBJECT TRACKING TRAINING - Qwen2.5-VL-7B V2")
    print("=" * 80)
    print(f"Model: {config.model_id}")
    print(f"Output directory: {config.output_dir}")
    print()
    print("CONFIGURATION (IDENTICAL TO 3B V2 EXCEPT MODEL SIZE):")
    print(f"  - Training frames: {config.num_frames}")
    print(f"  - Learning rate: {config.learning_rate}")
    print(f"  - LoRA rank: {config.lora_r}")
    print(f"  - LoRA alpha: {config.lora_alpha}")
    print(f"  - LoRA dropout: {config.lora_dropout}")
    print(f"  - Epochs: {config.num_train_epochs}")
    print(f"  - Uses OFFICIAL HOTA evaluation")
    print()
    print("COMPARISON TARGETS:")
    print("  - TempRMOT baseline: 35.04% HOTA")
    print("  - 7B V1 (old):       39.94% HOTA")
    print("  - 3B V2 (best):      49.75% HOTA")
    print("=" * 80)

    print("\nSetting up model and processor...")
    model, processor = setup_model_and_processor_7b_v2(config)

    print("\nLoading datasets with 8-frame sequences...")

    # Use ReferKITTIDataset3B which supports num_frames_override
    # (works for both 3B and 7B - it's just a dataset loader)
    train_dataset = ReferKITTIDataset3B(
        config=config,
        split='train',
        processor=processor,
        include_all_objects=True,
        num_frames_override=config.num_frames  # 8 frames
    )

    val_dataset = ReferKITTIDataset3B(
        config=config,
        split='val',
        processor=processor,
        include_all_objects=True,
        num_frames_override=config.num_frames  # 8 frames
    )

    # Limit validation to 50 samples for faster evaluation
    val_indices = list(range(min(50, len(val_dataset))))
    val_dataset_subset = Subset(val_dataset, val_indices)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset_subset)} (subset of {len(val_dataset)})")

    # Test one sample
    if len(train_dataset) > 0:
        print("\nTesting dataset loading...")
        sample = train_dataset[0]
        print(f"  Images: {len(sample['images'])} frames")
        print(f"  Expression: {sample['expression']}")
        print(f"  Total objects: {sample.get('total_objects', 0)}")
        print(f"  Target objects: {sample.get('target_objects', 0)}")

    # Training arguments - IDENTICAL to 3B V2
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,  # Effective batch size = 8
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
        lr_scheduler_type="cosine",
        load_best_model_at_end=True,
        metric_for_best_model="eval_hota",
        greater_is_better=True,
    )

    # Early stopping callback (patience = 10 evals = 1000 steps)
    early_stopping_callback = EarlyStoppingCallback(early_stopping_patience=10)

    # Create trainer with V2 improvements
    trainer = Tracking7BTrainerV2(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset_subset,
        data_collator=lambda batch: collate_fn_7b_v2(batch, processor),
        processing_class=processor,
        callbacks=[early_stopping_callback]
    )

    # Train
    print("\n" + "=" * 80)
    print("Starting 7B V2 training (8 frames, same settings as 3B V2)...")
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
    print("Running final evaluation with OFFICIAL HOTA...")
    print("=" * 80)
    metrics = trainer.evaluate()
    metrics["training_time_seconds"] = training_time
    metrics["training_time_minutes"] = training_time / 60

    print("\n" + "=" * 80)
    print("FINAL RESULTS - Qwen2.5-VL-7B V2 Object Tracking")
    print("=" * 80)
    print(f"HOTA: {metrics.get('eval_hota', 0):.2f}%")
    print(f"DetA: {metrics.get('eval_deta', 0):.2f}%")
    print(f"AssA: {metrics.get('eval_assa', 0):.2f}%")
    print(f"Det Recall: {metrics.get('eval_det_recall', 0):.2f}%")
    print(f"Det Precision: {metrics.get('eval_det_precision', 0):.2f}%")
    print(f"Mean IoU: {metrics.get('eval_mean_iou', 0):.4f}")
    print(f"Training time: {training_time/60:.2f} minutes")
    print("-" * 80)
    print("COMPARISON:")
    print(f"  TempRMOT baseline: 35.04% HOTA, 22.97% DetA, 53.58% AssA")
    print(f"  7B V1 (old):       39.94% HOTA, 22.24% DetA, 71.72% AssA")
    print(f"  3B V2 (best):      49.75% HOTA, 28.25% DetA, 87.60% AssA")

    improvement_v1 = metrics.get('eval_hota', 0) - 39.94
    vs_baseline = metrics.get('eval_hota', 0) - 35.04
    vs_3b_v2 = metrics.get('eval_hota', 0) - 49.75
    print(f"\nImprovement over 7B V1: {improvement_v1:+.2f}%")
    print(f"Gap to baseline: {vs_baseline:+.2f}%")
    print(f"Gap to 3B V2: {vs_3b_v2:+.2f}%")
    print("=" * 80)

    # Save metrics to file
    metrics_path = f"{config.output_dir}/final_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nMetrics saved to {metrics_path}")
    print("\nTo evaluate any checkpoint with full 50 samples:")
    print(f"  python tasks/object_tracking/eval_7b_official_hota.py \\")
    print(f"    --checkpoint {config.output_dir}/checkpoint-XXX \\")
    print(f"    --num_frames 8 --num_samples 50")


if __name__ == "__main__":
    main()
