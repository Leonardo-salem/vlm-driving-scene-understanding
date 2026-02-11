"""
Restructure VQA training data from single-turn to multi-turn format.

Before: 393K single-turn samples (each loads 5 images independently)
After:  ~28K multi-turn samples (each loads 5 images ONCE, multiple QA turns)

This speeds up tokenization ~14x because images are only processed once per group
instead of once per QA pair.

Format:
  Before (single-turn):
    {"conversations": [{"from":"human","value":"<image>...\n[VQA] Q1"},{"from":"gpt","value":"A1"}], "images":[...5 imgs...]}
    {"conversations": [{"from":"human","value":"<image>...\n[VQA] Q2"},{"from":"gpt","value":"A2"}], "images":[...same 5 imgs...]}

  After (multi-turn):
    {"conversations": [
        {"from":"human","value":"<image>...\n[VQA] Q1"},{"from":"gpt","value":"A1"},
        {"from":"human","value":"[VQA] Q2"},{"from":"gpt","value":"A2"},
        ...
    ], "images":[...5 imgs (loaded once)...]}
"""
import json
import os
import random

PROJECT = '.'
INPUT_FILE = os.path.join(PROJECT, 'data/processed/vqa_train.json')
OUTPUT_FILE = os.path.join(PROJECT, 'data/processed/vqa_train_multiturn.json')

print("Loading VQA training data...")
data = json.load(open(INPUT_FILE))
print(f"Loaded {len(data):,} single-turn samples")

# Group by image set
groups = {}
for item in data:
    key = tuple(item.get('images', []))
    if key not in groups:
        groups[key] = []
    groups[key].append(item)

print(f"Grouped into {len(groups):,} unique image sets")
print(f"Average QA pairs per group: {len(data)/len(groups):.1f}")

# Convert each group to multi-turn format
MAX_TURNS = 50  # Max QA turns per sample (to stay within cutoff_len=4096)
multiturn_data = []
total_qa_pairs = 0
split_count = 0

for images_tuple, items in groups.items():
    images_list = list(images_tuple)

    # Shuffle QA pairs within group for training diversity
    random.seed(42)
    random.shuffle(items)

    # Split into chunks if group is too large
    chunks = []
    for i in range(0, len(items), MAX_TURNS):
        chunks.append(items[i:i+MAX_TURNS])

    if len(chunks) > 1:
        split_count += 1

    for chunk_idx, chunk in enumerate(chunks):
        conversations = []
        for turn_idx, item in enumerate(chunk):
            question_text = item['conversations'][0]['value']
            answer_text = item['conversations'][1]['value'] if len(item['conversations']) > 1 else ''

            if turn_idx == 0:
                # First turn: keep the <image> tags
                human_msg = question_text
            else:
                # Subsequent turns: strip <image> tags (images already loaded)
                human_msg = question_text
                # Remove all <image> tags and leading newlines
                while '<image>' in human_msg:
                    human_msg = human_msg.replace('<image>', '', 1)
                human_msg = human_msg.lstrip('\n')

            conversations.append({"from": "human", "value": human_msg})
            conversations.append({"from": "gpt", "value": answer_text})
            total_qa_pairs += 1

        # Build multi-turn sample
        sample = {
            "conversations": conversations,
            "images": images_list,
        }

        # Preserve question_id from first item for tracking
        if 'question_id' in chunk[0]:
            sample['id'] = f"multiturn_{chunk[0]['question_id']}"
            if chunk_idx > 0:
                sample['id'] += f"_part{chunk_idx}"

        multiturn_data.append(sample)

# Shuffle the final dataset
random.seed(42)
random.shuffle(multiturn_data)

print(f"\nResult:")
print(f"  Multi-turn samples: {len(multiturn_data):,}")
print(f"  Total QA pairs preserved: {total_qa_pairs:,}")
print(f"  Groups that needed splitting: {split_count}")
print(f"  Reduction ratio: {len(data)/len(multiturn_data):.1f}x fewer samples")

# Validate
assert total_qa_pairs == len(data), f"QA pair count mismatch: {total_qa_pairs} vs {len(data)}"

# Check image tag counts match
errors = 0
for i, sample in enumerate(multiturn_data[:100]):
    n_image_tags = sum(conv['value'].count('<image>') for conv in sample['conversations'])
    n_images = len(sample['images'])
    if n_image_tags != n_images:
        print(f"  ERROR sample {i}: {n_image_tags} <image> tags vs {n_images} images")
        errors += 1

if errors == 0:
    print("  Validation passed: <image> tag counts match image counts (checked first 100)")
else:
    print(f"  WARNING: {errors} samples with mismatched image/tag counts!")

# Estimate token savings
print(f"\nTokenization speedup estimate:")
print(f"  Before: {len(data):,} samples × 5 images = {len(data)*5:,} image loads")
print(f"  After:  {len(multiturn_data):,} samples × 5 images = {len(multiturn_data)*5:,} image loads")
print(f"  Image loads saved: {(len(data)-len(multiturn_data))*5:,} ({(1-len(multiturn_data)/len(data))*100:.0f}% reduction)")

# Save
with open(OUTPUT_FILE, 'w') as f:
    json.dump(multiturn_data, f, ensure_ascii=False)
print(f"\nSaved to: {OUTPUT_FILE}")
print(f"File size: {os.path.getsize(OUTPUT_FILE)/1024/1024:.1f} MB")

# Show a sample
print(f"\nSample multi-turn entry (first one):")
sample = multiturn_data[0]
print(f"  Images: {len(sample['images'])} files")
print(f"  Turns: {len(sample['conversations'])//2} QA pairs")
for i in range(0, min(6, len(sample['conversations'])), 2):
    q = sample['conversations'][i]['value'][:80]
    a = sample['conversations'][i+1]['value'][:80]
    print(f"  Turn {i//2+1}:")
    print(f"    Q: {q}")
    print(f"    A: {a}")
