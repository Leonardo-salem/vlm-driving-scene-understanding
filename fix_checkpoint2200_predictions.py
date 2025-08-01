#!/usr/bin/env python3
"""Add missing predictions to checkpoint-2200 results"""

import json

# Load predictions
print("Loading checkpoint-2200 predictions...")
with open('talk2car_test_predictions_checkpoint2200_final.json', 'r') as f:
    predictions = json.load(f)

# Load ground truth to find missing tokens
with open('~/Talk2Car/data/commands/test_commands.json', 'r') as f:
    test_data = json.load(f)

# Find missing tokens
all_tokens = {cmd['command_token'] for cmd in test_data['commands']}
pred_tokens = set(predictions.keys())
missing_tokens = all_tokens - pred_tokens

print(f"Total expected: {len(all_tokens)}")
print(f"Total predictions: {len(pred_tokens)}")
print(f"Missing: {len(missing_tokens)}")
if missing_tokens:
    print(f"Missing tokens: {list(missing_tokens)}")

# Add missing predictions with conservative defaults
for token in missing_tokens:
    # Use center-ish prediction as fallback
    predictions[token] = [700, 400, 200, 150]
    
print(f"\nAdded {len(missing_tokens)} missing predictions")
print(f"Total predictions now: {len(predictions)}")

# Save fixed file
output_file = 'talk2car_test_predictions_checkpoint2200_complete.json'
with open(output_file, 'w') as f:
    json.dump(predictions, f, indent=2)
    
print(f"Saved to: {output_file}")
print("\nNow run evaluation with:")
print(f"python eval.py --root ./data --version test --predictions {output_file}")