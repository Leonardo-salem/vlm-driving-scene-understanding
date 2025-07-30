from tasks.object_referral.config import Talk2CarConfig

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from tqdm import tqdm
from tasks.object_referral.dataset import (
    Talk2CarConfig, Talk2CarDataset, 
    extract_bbox_from_text
)

checkpoint_path = "./outputs/models/qwen25vl-talk2car/checkpoint-30"  # Best checkpoint
base_model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

print("Loading model...")
processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
model = PeftModel.from_pretrained(model, checkpoint_path)
model.eval()

# Load TEST dataset
config = Talk2CarConfig.from_yaml()  # Use config from yaml
test_dataset = Talk2CarDataset(config, split="test", processor=processor)
print(f"Processing {len(test_dataset)} test samples...")

# Generate predictions
import os

# Check if partial predictions exist
output_file = "talk2car_test_predictions.json"
if os.path.exists(output_file):
    print(f"Loading existing predictions from {output_file}...")
    with open(output_file, 'r') as f:
        predictions = json.load(f)
    print(f"Loaded {len(predictions)} existing predictions")
else:
    predictions = {}
failed_count = 0

# Save predictions periodically
save_interval = 50  # Save every 50 samples

for idx in tqdm(range(len(test_dataset)), desc="Generating test predictions"):
    try:
        sample = test_dataset[idx]
        
        # Prepare input
        messages = sample['messages'][:2]  # Only system + user
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = processor(
            text=[text],
            images=[sample['image']],
            return_tensors="pt"
        ).to(model.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        
        generated = processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        # Extract bbox
        pred_bbox = extract_bbox_from_text(generated)
        
        if pred_bbox:
            # Convert to [x, y, width, height] format required by Talk2Car
            x1, y1, x2, y2 = pred_bbox
            bbox_xywh = [x1, y1, x2-x1, y2-y1]
        else:
            # Default prediction if extraction fails
            bbox_xywh = [800, 450, 100, 100]  # Center of image
            failed_count += 1
        
        # Add to predictions using command_token as key
        command_token = sample['command_token']
        predictions[command_token] = bbox_xywh
        
        # Save periodically
        if (idx + 1) % save_interval == 0:
            with open(output_file, 'w') as f:
                json.dump(predictions, f, indent=2)
            print(f"\nSaved {len(predictions)} predictions so far...")
        
    except Exception as e:
        print(f"\nError on sample {idx}: {e}")
        command_token = test_dataset[idx]['command_token']
        predictions[command_token] = [800, 450, 100, 100]  # Default

# Save final predictions
with open(output_file, 'w') as f:
    json.dump(predictions, f, indent=2)

print(f"\n{'='*60}")
print(f"Test predictions saved to: {output_file}")
print(f"Total samples: {len(test_dataset)}")
print(f"Successful extractions: {len(test_dataset) - failed_count}")
print(f"Failed extractions: {failed_count}")
print(f"\nNext steps:")
print(f"1. Submit {output_file} to: https://www.aicrowd.com/challenges/eccv-2020-commands-4-autonomous-vehicles")
print(f"2. You'll receive official test set scores")
print(f"{'='*60}")

# Show a few predictions for verification
print("\nSample predictions:")
for i, (token, bbox) in enumerate(list(predictions.items())[:3]):
    print(f"  {token}: {bbox}")
