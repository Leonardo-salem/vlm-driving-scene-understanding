import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tasks.object_referral.config import Talk2CarConfig

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tqdm import tqdm
import numpy as np
from tasks.object_referral.dataset import (
    Talk2CarConfig, Talk2CarDataset, 
    extract_bbox_from_text, compute_iou
)

# Use the checkpoint of epochs 100 with the first set hyperparameters
checkpoint_path = "outputs/models/qwen25vl-talk2car-final"  # saved checkpoint-100 with the first set hyperparameters
base_model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

print("Loading ORIGINAL model (checkpoint-100 with LoRA r=8)...")
processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
model = PeftModel.from_pretrained(model, checkpoint_path)
model.eval()
print("Model loaded successfully!")

# Load validation dataset
config = Talk2CarConfig.from_yaml()
val_dataset = Talk2CarDataset(config, split="val", processor=processor)

# Evaluate on FULL validation set
print(f"\nEvaluating ORIGINAL checkpoint on {len(val_dataset)} validation samples...")
all_ious = []
successful_predictions = 0
failed_extractions = 0

# Process in batches for progress tracking
batch_size = 50
for batch_start in tqdm(range(0, len(val_dataset), batch_size), desc="Evaluating batches"):
    batch_end = min(batch_start + batch_size, len(val_dataset))
    
    for idx in range(batch_start, batch_end):
        try:
            sample = val_dataset[idx]
            messages = sample['messages'][:2]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            inputs = processor(
                text=[text],
                images=[sample['image']],
                return_tensors="pt"
            ).to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
            
            generated = processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            pred_bbox = extract_bbox_from_text(generated)
            
            if pred_bbox:
                gt_bbox = sample['bbox']
                iou = compute_iou(pred_bbox, gt_bbox)
                all_ious.append(iou)
                if iou >= 0.5:
                    successful_predictions += 1
            else:
                all_ious.append(0.0)
                failed_extractions += 1
                
        except Exception as e:
            print(f"\nError on sample {idx}: {e}")
            all_ious.append(0.0)

# Calculate final metrics
print("\n" + "="*60)
print("ORIGINAL CHECKPOINT RESULTS (Full Validation Set):")
print("="*60)
print(f"Checkpoint: {checkpoint_path} (LoRA r=8)")
print(f"Total samples: {len(val_dataset)}")
print(f"Successful bbox extractions: {len(val_dataset) - failed_extractions}")
print(f"Failed bbox extractions: {failed_extractions}")
print(f"\n*** AP50 (IoU >= 0.5): {successful_predictions}/{len(val_dataset)} = {100*successful_predictions/len(val_dataset):.2f}% ***")
print(f"Mean IoU: {np.mean(all_ious):.3f}")
print(f"Median IoU: {np.median(all_ious):.3f}")

# IoU distribution
print("\nIoU Distribution:")
iou_ranges = [(0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)]
for low, high in iou_ranges:
    count = sum(1 for iou in all_ious if low <= iou < high)
    print(f"  [{low:.1f}, {high:.1f}): {count} samples ({100*count/len(all_ious):.1f}%)")

# Direct comparison with checkpoint-519
print("\n" + "="*60)
print("COMPARISON:")
print("Original checkpoint-100 (LoRA r=8): THIS EVALUATION")  
print("New checkpoint-519 (LoRA r=16): 62.64% AP50")
print("="*60)
