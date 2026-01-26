"""
IMPROVED Training script for Qwen2.5-VL-3B on Refer-KITTI Multi-Object Tracking.

Version 2 improvements over train_3b.py:
1. Configurable training frames (default: 8, use 5 for fair TempRMOT comparison)
2. Increased LoRA capacity: r=32, alpha=64 (same as 7B)
3. Higher learning rate: 5e-5 (between 7B's 1e-4 and original 3B's 2e-5)
4. More training epochs: 5 epochs (vs 3)
5. Uses OFFICIAL HOTA implementation for evaluation
6. Save checkpoints more frequently for better model selection

Usage:
    # Train with 5 frames (fair comparison with TempRMOT - they train with 5, test with 8)
    python train_3b_v2.py --train_frames 5

    # Train with 8 frames (shows VLM advantage - can train with more frames)
    python train_3b_v2.py --train_frames 8

Target: Beat TempRMOT baseline (35.04% HOTA with 8 frames)

Note: TempRMOT trains with 5 frames and tests with 8 frames.
      VLMs can train with more frames, which may improve performance.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse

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


def collate_fn_3b_v2(batch, processor):
    """
    Collate function for 3B v2 multi-object tracking.
    Optimized for 8-frame sequences.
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


def setup_model_and_processor_3b_v2(config):
    """Set up Qwen2.5-VL-3B model with IMPROVED QLoRA settings"""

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

    # IMPROVED LoRA configuration - same as 7B for better capacity
    lora_config = LoraConfig(
        r=config.lora_r,              # 32 (increased from 16)
        lora_alpha=config.lora_alpha,  # 64 (increased from 32)
        lora_dropout=config.lora_dropout,  # 0.05 (reduced from 0.1)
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


class Tracking3BTrainerV2(TrackingTrainer):
    """
    Extended trainer for 3B v2 model with OFFICIAL HOTA evaluation.

    Key improvements:
    - Uses official HOTA implementation (frame-by-frame matching)
    - Better logging of detection statistics
    - Monitors detection recall (the main problem to fix)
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

        self.log(metrics)
        return metrics


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Train Qwen2.5-VL-3B for multi-object tracking"
    )
    parser.add_argument(
        "--train_frames",
        type=int,
        default=5,
        choices=[3, 5, 8, 10, 12],
        help="Number of frames for training (default: 5 to match TempRMOT). "
             "Use 8 to show VLM advantage over TempRMOT."
    )
    parser.add_argument(
        "--test_frames",
        type=int,
        default=8,
        help="Number of frames for evaluation (default: 8 to match TempRMOT testing)"
    )
    parser.add_argument(
        "--output_suffix",
        type=str,
        default=None,
        help="Optional suffix for output directory (e.g., 'experiment1')"
    )
    return parser.parse_args()


def main():
    """Main training function for 3B v2 multi-object tracking"""

    # Parse command line arguments
    args = parse_args()

    # Track training time
    start_time = time.time()

    # Set seed for reproducibility
    set_seed(42)

    # Load base config and override for 3B v2
    config = TrackingConfig.from_yaml()

    # ============================================================
    # KEY CHANGES FOR V2
    # ============================================================

    # Model
    config.model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

    # Output directory based on frame count
    if args.output_suffix:
        config.output_dir = f"/extra-volume-300gb/models/qwen25vl-3b-tracking-{args.train_frames}f-{args.output_suffix}"
    else:
        config.output_dir = f"/extra-volume-300gb/models/qwen25vl-3b-tracking-{args.train_frames}f"

    # Training frames - configurable via command line
    # TempRMOT: trains with 5 frames, tests with 8 frames
    # Use --train_frames 5 for fair comparison, --train_frames 8 to show VLM advantage
    config.num_frames = args.train_frames

    # IMPROVED: Higher learning rate (between 7B's 1e-4 and v1's 2e-5)
    config.learning_rate = 5e-5  # Increased from 2e-5

    # IMPROVED: Larger LoRA capacity (same as 7B)
    config.lora_r = 32           # Increased from 16
    config.lora_alpha = 64       # Increased from 32
    config.lora_dropout = 0.05   # Reduced from 0.1 (less regularization)

    # Training settings
    config.weight_decay = 0.01
    config.warmup_ratio = 0.03
    config.num_train_epochs = 5  # Increased from 3
    config.save_steps = 100      # More frequent saves
    config.eval_steps = 100      # More frequent eval
    config.save_total_limit = 20

    # ============================================================

    torch.cuda.empty_cache()

    print("=" * 80)
    print("MULTI-OBJECT TRACKING TRAINING - Qwen2.5-VL-3B")
    print("=" * 80)
    print(f"Model: {config.model_id}")
    print(f"Output directory: {config.output_dir}")
    print()
    print("FRAME CONFIGURATION:")
    print(f"  - Training frames: {args.train_frames}")
    print(f"  - Testing frames:  {args.test_frames}")
    if args.train_frames == 5:
        print(f"  - Mode: FAIR COMPARISON (matching TempRMOT training protocol)")
    elif args.train_frames == 8:
        print(f"  - Mode: VLM ADVANTAGE (more training frames than TempRMOT)")
    else:
        print(f"  - Mode: EXPERIMENTAL ({args.train_frames} frames)")
    print()
    print("OTHER SETTINGS:")
    print(f"  - Learning rate: {config.learning_rate}")
    print(f"  - LoRA rank: {config.lora_r}, alpha: {config.lora_alpha}, dropout: {config.lora_dropout}")
    print(f"  - Epochs: {config.num_train_epochs}")
    print(f"  - Uses OFFICIAL HOTA evaluation")
    print()
    print("BASELINE COMPARISON:")
    print(f"  - TempRMOT: 35.04% HOTA (trains with 5 frames, tests with 8)")
    print("=" * 80)

    print("\nSetting up model and processor...")
    model, processor = setup_model_and_processor_3b_v2(config)

    print(f"\nLoading datasets...")
    print(f"  - Training: {args.train_frames} frames")
    print(f"  - Validation: {args.test_frames} frames (for evaluation during training)")

    # Use ReferKITTIDataset3B which supports num_frames_override
    train_dataset = ReferKITTIDataset3B(
        config=config,
        split='train',
        processor=processor,
        include_all_objects=True,
        num_frames_override=args.train_frames  # Training frames
    )

    val_dataset = ReferKITTIDataset3B(
        config=config,
        split='val',
        processor=processor,
        include_all_objects=True,
        num_frames_override=args.test_frames  # Test frames (8 for TempRMOT comparison)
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

    # Training arguments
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
    trainer = Tracking3BTrainerV2(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset_subset,
        data_collator=lambda batch: collate_fn_3b_v2(batch, processor),
        processing_class=processor,
        callbacks=[early_stopping_callback]
    )

    # Train
    print("\n" + "=" * 80)
    print(f"Starting 3B training ({args.train_frames} train frames, {args.test_frames} test frames)...")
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
    print("FINAL RESULTS - Qwen2.5-VL-3B Object Tracking")
    print("=" * 80)
    print(f"Configuration: {args.train_frames} train frames, {args.test_frames} test frames")
    print("-" * 80)
    print(f"HOTA: {metrics.get('eval_hota', 0):.2f}%")
    print(f"DetA: {metrics.get('eval_deta', 0):.2f}%")
    print(f"AssA: {metrics.get('eval_assa', 0):.2f}%")
    print(f"Det Recall: {metrics.get('eval_det_recall', 0):.2f}%")
    print(f"Det Precision: {metrics.get('eval_det_precision', 0):.2f}%")
    print(f"Mean IoU: {metrics.get('eval_mean_iou', 0):.4f}")
    print(f"Training time: {training_time/60:.2f} minutes")
    print("-" * 80)
    print("BASELINE COMPARISON:")
    print(f"  TempRMOT (5 train, 8 test): 35.04% HOTA, 22.97% DetA, 53.58% AssA")

    vs_baseline = metrics.get('eval_hota', 0) - 35.04
    print(f"\n  This model vs TempRMOT: {vs_baseline:+.2f}% HOTA")
    print("=" * 80)

    # Save metrics to file with configuration info
    metrics["train_frames"] = args.train_frames
    metrics["test_frames"] = args.test_frames
    metrics_path = f"{config.output_dir}/final_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nMetrics saved to {metrics_path}")
    print("\nTo evaluate any checkpoint with full 50 samples:")
    print(f"  python tasks/object_tracking/eval_3b_official_hota.py \\")
    print(f"    --checkpoint {config.output_dir}/checkpoint-XXX \\")
    print(f"    --num_frames {args.test_frames} --num_samples 50")


if __name__ == "__main__":
    main()
