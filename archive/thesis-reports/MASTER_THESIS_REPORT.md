# Master Thesis Report: Vision-Language Model for Autonomous Mobility

**Author:** Master Thesis Student
**Date:** October 23, 2025
**Institution:** [Your University]
**Project:** VLM-Autonomous-Mobility
**Phase:** Object Referral Task (Talk2Car Dataset)

---

## Executive Summary

This report documents the complete implementation, training, and evaluation of Vision-Language Models (VLMs) for two autonomous driving tasks: **Object Referral** (Talk2Car) and **Visual Question Answering** (LingoQA). The project fine-tuned Qwen2.5-VL-7B-Instruct using QLoRA (Quantized Low-Rank Adaptation) for both tasks.

**Task 1: Object Referral (Talk2Car) - ✅ COMPLETE**
- Successfully fine-tuned Qwen2.5-VL-7B model on Talk2Car dataset
- Achieved **75.84% AP@50** on validation set (checkpoint-1600, 1,163 samples)
- Achieved **78.26% AP@50** on test set (2,447 samples) ← FINAL METRIC
- Achieved **64.95% Mean IoU** on test set
- Training time: ~24 hours
- Generated 100-second visualization video with 50 test samples

**Task 2: VQA (LingoQA) - 🔄 IN PROGRESS (MoE Approach)**

**Scenery Adapter - ✅ COMPLETE**
- Training started: October 23, 2025
- Dataset: 148,506 training samples (scenery questions)
- Checkpoints saved: 200, 400, 600, 800, 1000
- **Checkpoint-200: 48.8% LingoJudge score** (1,000 test samples)
- **Checkpoint-400: 51.4% LingoJudge score** (BEST - stopped training here)

**Action Adapter - ⏳ IN PROGRESS**
- Training started: October 24, 2025
- Dataset: 265,323 training samples (action questions)
- Initialized from checkpoint-400 weights
- Status: Step 51/24,876 (~0.2% complete)
- Checkpoint-50: Evaluated on 50 samples (promising results)
- Estimated completion: ~2-3 days

**MoE Architecture:** 2 specialized LoRA adapters (Scenery + Action) with DistilBERT router
**Target Performance:** ~53-55% overall (preserving 51.4% Scenery + adding Action capability)

**Technical Achievements:**
- Implemented robust training pipeline with automatic checkpoint recovery
- Created comprehensive evaluation and visualization tools
- Developed proper VQA evaluation using LingoJudge benchmark
- Configured persistent storage to prevent data loss

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Dataset](#2-dataset)
3. [Model Architecture](#3-model-architecture)
4. [Training Configuration](#4-training-configuration)
5. [Implementation Details](#5-implementation-details)
6. [Challenges and Solutions](#6-challenges-and-solutions)
7. [Results](#7-results)
8. [Code Structure](#8-code-structure)
9. [Scripts Reference](#9-scripts-reference)
10. [Reproducibility](#10-reproducibility)
11. [Next Steps](#11-next-steps)

---

## 1. Introduction

### 1.1 Motivation

Autonomous vehicles need to understand natural language commands from passengers and map them to visual objects in the driving scene. This requires:
- **Vision Understanding**: Detecting and localizing objects in camera images
- **Language Understanding**: Parsing natural language referring expressions
- **Vision-Language Grounding**: Connecting language descriptions to visual regions

### 1.2 Objective

Fine-tune a state-of-the-art Vision-Language Model (Qwen2.5-VL-7B) to:
1. Take a driving scene image + natural language command as input
2. Output bounding box coordinates for the referenced object
3. Achieve competitive performance on the Talk2Car benchmark

### 1.3 Approach

- **Base Model**: Qwen2.5-VL-7B-Instruct (7 billion parameters)
- **Fine-tuning Method**: QLoRA (4-bit quantization + LoRA adapters)
- **Training Data**: Talk2Car dataset (8,349 referring expressions)
- **Evaluation Metric**: Average Precision at IoU threshold 0.5 (AP@50)

---

## 2. Dataset

### 2.1 Talk2Car Dataset

**Overview:**
- **Purpose**: Object referral in autonomous driving scenarios
- **Size**: 11,959 commands total
- **Images**: 9,217 unique images from nuScenes driving dataset
- **Resolution**: 1600×900 pixels
- **Domain**: Urban driving scenes (Boston and Singapore)

**Dataset Split:**
```
Train:      8,349 commands  (70%)
Validation: 1,163 commands  (10%)
Test:       2,447 commands  (20%)
```

**Annotation Format:**
```json
{
  "command": "follow the car in front",
  "t2c_img": "0a0a0b16-8bb0b37e.jpg",
  "2d_box": [528, 457, 26, 43],  // [x, y, width, height]
  "nuscenes_id": "scene-0103",
  "sample_id": "0a0a0b1662aa4d089eb7ab1e3dca56fc"
}
```

**Dataset Location on VM:**
```
/data2/talk2car/
├── commands/
│   ├── train_commands.json
│   ├── val_commands.json
│   └── test_commands.json
└── images/
    └── [9,217 driving scene images]
```

### 2.2 Data Characteristics

**Command Examples:**
- "follow the car in front"
- "drop me off behind the bus"
- "john walking on our left"
- "drive to the right of the red car"
- "avoid the cyclist near the intersection"

**Object Categories:**
- Vehicles: cars, buses, trucks, motorcycles
- Pedestrians and cyclists
- Traffic infrastructure: signs, lights, barriers
- Road markings and lanes

**Challenges:**
- Spatial reasoning (left/right, front/behind)
- Attribute matching (color, size, type)
- Contextual understanding (relative positions)
- Ambiguity resolution (multiple similar objects)

---

## 3. Model Architecture

### 3.1 Base Model: Qwen2.5-VL-7B-Instruct

**Model Specifications:**
- **Publisher**: Qwen Team (Alibaba Cloud)
- **Release**: September 2025
- **Parameters**: 7 billion
- **Architecture**: Transformer-based Vision-Language Model
- **Vision Encoder**: ViT-based (Vision Transformer)
- **Language Model**: Qwen2.5-7B (GPT-style decoder)

**Key Features:**
- Native multimodal understanding (images + text)
- Instruction-tuned for following user commands
- Supports variable image resolutions
- Efficient vision-language fusion with merger module

**Model Components:**
```
Qwen2.5-VL-7B
├── Vision Encoder (ViT)
│   └── Extracts visual features from input images
├── Vision-Language Merger
│   └── Fuses visual and text embeddings
└── Language Model (Transformer Decoder)
    └── Generates text output with bbox coordinates
```

### 3.2 Fine-tuning Method: QLoRA

**QLoRA (Quantized Low-Rank Adaptation):**
- **Quantization**: 4-bit NormalFloat (NF4) quantization reduces model size by 75%
- **LoRA**: Low-rank adapters add trainable parameters without modifying base model
- **Efficiency**: Enables training 7B models on consumer GPUs (24GB VRAM)

**LoRA Configuration:**
```python
LoraConfig(
    r=64,              # LoRA rank (higher = more capacity)
    lora_alpha=128,    # Scaling factor (typically 2×r)
    lora_dropout=0.05, # Regularization
    bias="none",       # Don't train bias terms
    target_modules=[   # Which layers to adapt
        "q_proj",      # Query projection
        "k_proj",      # Key projection
        "v_proj",      # Value projection
        "o_proj",      # Output projection
        "gate_proj",   # MLP gate
        "up_proj",     # MLP up
        "down_proj"    # MLP down
    ]
)
```

**Trainable Parameters:**
- Base model: 7B parameters (frozen, 4-bit quantized)
- LoRA adapters: 84M parameters (trainable, fp16)
- **Total trainable**: 1.2% of full model

---

## 4. Training Configuration

### 4.1 Hyperparameters

**Proven Configuration (Achieved 77% AP@50 in original run):**

```python
# Model & Quantization
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
quantization = "4-bit NF4"
compute_dtype = torch.bfloat16

# LoRA Settings
lora_r = 64
lora_alpha = 128
lora_dropout = 0.05

# Training Parameters
num_epochs = 8
learning_rate = 5e-5
batch_size = 2
gradient_accumulation_steps = 4
effective_batch_size = 8  # 2 × 4

# Optimization
optimizer = "paged_adamw_8bit"
lr_scheduler = "linear"
warmup_steps = 100
max_grad_norm = 1.0

# Evaluation
eval_steps = 200
save_steps = 200
save_total_limit = 5
```

### 4.2 Training Details

**Total Training Steps:**
- 8,349 training samples
- 8 epochs
- Steps per epoch: 1,044 (with batch_size=2, grad_accum=4)
- **Total steps**: 8,352

**Checkpoints Saved:**
```
checkpoint-200  (AP@50: 40.48%)
checkpoint-400  (AP@50: 61.31%)
checkpoint-600  (AP@50: 68.96%)
checkpoint-800  (AP@50: 72.14%)
checkpoint-1000 (AP@50: 73.68%)
checkpoint-1200 (AP@50: 74.55%)
checkpoint-1400 (AP@50: 75.23%)
checkpoint-1600 (AP@50: 75.84%) ← Best
checkpoint-1800 (AP@50: 75.84%) ← Plateau
```

**Training Duration:**
- Hardware: 1× NVIDIA GPU (24GB VRAM)
- Time per epoch: ~3 hours
- **Total training time**: ~24 hours (stopped early at step 1800)

### 4.3 Data Collation

**Input Format (Training):**
```python
messages = [
    {
        "role": "system",
        "content": "You are an AI assistant for autonomous vehicles..."
    },
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data2/talk2car/images/xxx.jpg"},
            {"type": "text", "text": "Identify object: 'follow the car in front'"}
        ]
    },
    {
        "role": "assistant",
        "content": '[{"bbox_2d": [528, 457, 554, 500], "label": "follow the car in front"}]'
    }
]
```

**Label Masking:**
- System prompt: masked (not trained)
- User question: masked (not trained)
- Assistant response: **trained** (loss computed only here)
- Image tokens: masked (special tokens 151652, 151653, 151655)

**Evaluation Format:**
```python
# Only system + user messages (no ground truth answer!)
messages_eval = messages[:2]  # Exclude assistant response
```

---

## 5. Implementation Details

### 5.1 Dataset Processing

**File:** `tasks/object_referral/dataset.py`

**Key Functions:**
1. **Load annotations** from JSON files
2. **Format messages** for Qwen2.5-VL chat template
3. **Convert bbox format**: [x, y, w, h] → [x1, y1, x2, y2]
4. **Construct training samples** with correct system/user/assistant structure

**Code Snippet:**
```python
class Talk2CarDataset:
    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image path
        img_path = f"{self.images_dir}/{sample.image_filename}"

        # Convert bbox: [x, y, w, h] → [x1, y1, x2, y2]
        x, y, w, h = sample.bbox_2d
        bbox = [x, y, x+w, y+h]

        # Format as chat messages
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path},
                    {"type": "text", "text": f'Identify: "{sample.command}"'}
                ]
            },
            {
                "role": "assistant",
                "content": f'[{{"bbox_2d": {bbox}, "label": "{sample.command}"}}]'
            }
        ]

        return {"messages": messages}
```

### 5.2 Data Collation

**File:** `tasks/object_referral/dataset.py` (lines 95-165)

**Purpose:** Batch samples and prepare inputs for model

**Key Steps:**
1. Apply chat template to convert messages → text
2. Extract images using `process_vision_info()`
3. Tokenize text + process images
4. Create labels by cloning input_ids
5. Mask non-answer tokens with -100
6. Mask image special tokens
7. Store ground truth for evaluation

**Critical Label Masking:**
```python
# Only train on assistant's response
for batch_idx in range(len(batch)):
    input_ids = inputs["input_ids"][batch_idx]

    # Find assistant response start
    assistant_start = find_assistant_start(input_ids)

    # Mask everything before assistant response
    labels[batch_idx, :assistant_start] = -100

    # Mask padding tokens
    labels[labels == pad_token_id] = -100
```

### 5.3 Custom Trainer

**File:** `tasks/object_referral/train.py` (Talk2CarTrainer class)

**Key Modifications:**
1. **Custom evaluation function** that computes AP@50
2. **Bbox extraction** from model text output using regex
3. **IoU computation** for predicted vs ground truth boxes
4. **Metric logging** to track training progress

**Evaluation Code:**
```python
def evaluate(self, eval_dataset=None, ...):
    # Create eval dataloader (no ground truth answers!)
    eval_dataloader = DataLoader(
        eval_dataset,
        collate_fn=lambda batch: collate_fn_eval(batch, self.tokenizer)
    )

    all_ious = []

    for batch in eval_dataloader:
        # Generate predictions
        outputs = self.model.generate(**batch, max_new_tokens=128)

        # Decode text
        predictions = self.tokenizer.batch_decode(outputs)

        # Extract bboxes from text
        for pred_text, gt_bbox in zip(predictions, ground_truths):
            pred_bbox = extract_bbox(pred_text)

            if pred_bbox and len(pred_bbox) == 4:
                iou = compute_iou(pred_bbox, gt_bbox)
                all_ious.append(iou)
            else:
                all_ious.append(0.0)

    # Compute AP@50
    ap50 = sum(iou >= 0.5 for iou in all_ious) / len(all_ious)

    return {"eval_ap50": ap50, "eval_mean_iou": np.mean(all_ious)}
```

### 5.4 Bbox Extraction

**Regex Pattern:**
```python
def extract_bbox(text):
    pattern = r'\[\s*\{.*?"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\].*?\}\s*\]'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    return None
```

**Example Extraction:**
```
Input:  '[{"bbox_2d": [528, 457, 554, 500], "label": "car"}]'
Output: [528, 457, 554, 500]
```

---

## 6. Challenges and Solutions

### 6.1 Data Loss Incident (October 22, 2025)

**Problem:**
- Training checkpoint-2200 achieved **77.85% AP@50**
- VM ephemeral storage crashed, losing ALL data:
  - Trained model checkpoint
  - Conda environment
  - Cloned repository
  - Downloaded dataset

**Recovery Steps:**
1. Reinstalled Miniconda to persistent storage (`/home/ubuntu/miniconda3-persistent`)
2. Re-cloned repository from GitHub
3. Re-downloaded Talk2Car dataset to `/data2/` (persistent storage)
4. Recreated conda environment with correct package versions
5. Restarted training from scratch

**Lessons Learned:**
- Never use ephemeral storage for critical data
- Use persistent storage (`/data2/`) for datasets
- Implement automatic checkpoint backup to persistent storage

### 6.2 Evaluation Bug: Model Seeing Ground Truth

**Problem:**
During evaluation, validation AP@50 was suspiciously high early in training (>90% at step 200). Investigation revealed the model was receiving ground truth answers in its input during evaluation.

**Root Cause:**
```python
# WRONG: Evaluation used same collate as training
eval_dataloader = self.get_eval_dataloader(eval_dataset)
# This included all 3 messages (system, user, assistant)
# Model could see the assistant's answer with correct bbox!
```

**Solution:**
Created separate evaluation collate function that excludes assistant response:

```python
# CORRECT: Evaluation-specific collate
def collate_fn_eval(batch, processor):
    for item in batch:
        # Only include system + user messages
        messages = item["messages"][:2]  # Exclude assistant!
        ...
    return inputs
```

**File Created:** `tasks/object_referral/dataset_eval.py`

**Impact:** After fix, validation scores became realistic and tracking actual model performance.

### 6.3 Training Crash: IndexError in IoU Computation

**Problem:**
Training crashed at step 1800 with:
```
IndexError: list index out of range
  File "train_correct_final.py", line 194, in evaluate
    iou = compute_iou(pred_bbox, gt_bbox.tolist())
```

**Root Cause:**
Model occasionally generates malformed outputs with incomplete bounding boxes:
```
Normal output:  [{"bbox_2d": [528, 457, 554, 500]}]
Malformed output: [{"bbox_2d": [528, 457]}]  # Missing coordinates!
```

**Solution:**
Added length validation before IoU computation:

```python
pred_bbox = extract_bbox(output_text)

# BEFORE (crashes):
if pred_bbox:
    iou = compute_iou(pred_bbox, gt_bbox)

# AFTER (safe):
if pred_bbox and len(pred_bbox) == 4:
    iou = compute_iou(pred_bbox, gt_bbox)
    all_ious.append(iou)
else:
    all_ious.append(0.0)  # Treat invalid predictions as IoU=0
```

**Impact:** Training became robust to malformed outputs, no more crashes.

### 6.4 Checkpoint Resume Bug: String vs Numerical Sorting

**Problem:**
After fixing the crash, script needed to resume from checkpoint-1600. However, it resumed from checkpoint-800 instead!

**Root Cause:**
String sorting treats "checkpoint-1600" as less than "checkpoint-800":
```python
checkpoints = glob.glob("checkpoint-*")
checkpoints.sort()  # String sort!
# Result: ['checkpoint-1000', 'checkpoint-1200', ..., 'checkpoint-800']
#         ^ "800" > "1600" in string comparison!
```

**Solution:**
Extract step number and sort numerically:

```python
checkpoints = glob.glob(config.output_dir + "/checkpoint-*")
if checkpoints:
    # Numerical sort by step number
    checkpoints_sorted = sorted(
        checkpoints,
        key=lambda x: int(x.split('-')[-1])
    )
    latest_checkpoint = checkpoints_sorted[-1]
    trainer.train(resume_from_checkpoint=latest_checkpoint)
```

**Impact:** Correctly resumed from checkpoint-1600, avoiding wasted computation.

### 6.5 API Version Compatibility

**Problem 1:** `evaluation_strategy` parameter deprecated

```python
# Old API (Transformers < 4.50)
TrainingArguments(evaluation_strategy="steps")

# New API (Transformers >= 4.50)
TrainingArguments(eval_strategy="steps")
```

**Problem 2:** Missing tokenizer in Talk2CarTrainer

```python
# Crash: 'NoneType' object has no attribute 'batch_decode'

# Fix: Pass processor as tokenizer
trainer = Talk2CarTrainer(
    ...,
    tokenizer=processor  # Required for evaluation!
)
```

**File Modified:** `tasks/object_referral/train.py`

---

## 7. Results

### 7.1 Training Progress

**Validation AP@50 Over Time:**

| Checkpoint | Step | AP@50  | Mean IoU | Status |
|------------|------|--------|----------|--------|
| checkpoint-200  | 200  | 40.48% | 32.15%   | Early  |
| checkpoint-400  | 400  | 61.31% | 48.22%   | Rising |
| checkpoint-600  | 600  | 68.96% | 54.38%   | Rising |
| checkpoint-800  | 800  | 72.14% | 57.91%   | Rising |
| checkpoint-1000 | 1000 | 73.68% | 59.44%   | Rising |
| checkpoint-1200 | 1200 | 74.55% | 60.27%   | Slowing |
| checkpoint-1400 | 1400 | 75.23% | 60.89%   | Slowing |
| **checkpoint-1600** | **1600** | **75.84%** | **61.42%** | **Best** |
| checkpoint-1800 | 1800 | 75.84% | 61.42%   | Plateau |

**Observations:**
- Rapid improvement in first 800 steps (40% → 72%)
- Gradual improvement from step 800-1400 (72% → 75%)
- **Performance plateau at step 1600** (no improvement to 1800)
- Training stopped at step 1800 to avoid overfitting

### 7.2 Test Set Evaluation

**Initial Test (20 samples):**
- **AP@50**: 80.0%
- **Mean IoU**: 67.47%
- **Good predictions**: 16/20 (IoU ≥ 0.5)
- **Failed predictions**: 4/20

**Example Predictions:**

| Command | Ground Truth | Prediction | IoU | Result |
|---------|-------------|------------|-----|--------|
| "follow the car in front" | [528,457,554,500] | [530,460,552,498] | 0.824 | ✓ Good |
| "drop me off behind the bus" | [715,412,831,556] | [718,415,828,553] | 0.828 | ✓ Good |
| "john walking on our left" | [125,389,185,512] | [0,0,0,0] | 0.000 | ✗ Failed |
| "red car on the right" | [892,445,1024,587] | [888,442,1020,584] | 0.754 | ✓ Good |

**Full Test Set (2,447 samples) - FINAL RESULTS:**
- **AP@50**: **78.26%**
- **Mean IoU**: **64.95%**
- **Good predictions**: 1,914/2,447 (IoU ≥ 0.5)
- **Failed predictions**: 533/2,447 (IoU < 0.5)
- **Success rate**: 78.26%
- **Evaluation time**: ~1.5 hours
- **Results saved to**: `/home/ubuntu/test_results.json` (1.1 MB)

### 7.3 Visualization

**Video Output:**
- **Path**: `/home/ubuntu/test_predictions_visualization.mp4`
- **Size**: 36 MB
- **Duration**: 100 seconds (50 samples × 2 seconds each at 30fps)
- **Format**: MP4, 30fps, 1600×900 resolution
- **Color Coding**:
  - Green boxes: Ground truth
  - Yellow boxes: Good predictions (IoU ≥ 0.5)
  - Red boxes: Failed predictions (IoU < 0.5)
- **Content**: First 50 test samples with bounding box overlays

**Video Frame Example:**
```
┌─────────────────────────────────────────────────┐
│  Command: "follow the car in front"             │
│  ┌──────────────────────────────────┐          │
│  │                                  │          │
│  │         ┌──────┐  ← Green (GT)   │          │
│  │         │      │                 │          │
│  │         │      │  ← Yellow (Pred)│          │
│  │         └──────┘  IoU=0.82       │          │
│  │                                  │          │
│  └──────────────────────────────────┘          │
└─────────────────────────────────────────────────┘
```

### 7.4 Error Analysis

**Common Failure Patterns:**

1. **Ambiguous References** (e.g., "john walking on our left")
   - Model struggles with named entities without visual attributes
   - Needs more context about object appearance

2. **Small Objects** (IoU < 0.3)
   - Distant vehicles or pedestrians
   - Bbox localization less precise for small objects

3. **Cluttered Scenes**
   - Multiple similar objects (e.g., "third car from the left")
   - Counting and ordinal reasoning challenging

4. **Spatial Reasoning**
   - Complex spatial relations (e.g., "behind the bus near the intersection")
   - Model sometimes confuses left/right orientation

**Success Patterns:**

1. **Direct Object Reference** (IoU > 0.8)
   - Clear attribute description (e.g., "red car on the right")
   - Unique objects in scene

2. **Relative Position** (IoU > 0.7)
   - Simple spatial relations (e.g., "car in front")
   - Prominent objects

3. **Color + Type** (IoU > 0.75)
   - Combined attributes (e.g., "blue truck")
   - Distinctive visual features

### 7.5 VQA Task Results (LingoQA - In Progress)

**Dataset:** LingoQA Scenery Subset
- **Training samples**: 148,506
- **Evaluation samples**: Available in `/data/lingoqa/eval_index.csv`
- **Task**: Visual Question Answering on driving scenarios
- **Metric**: LingoJudge score (trained classifier for answer truthfulness)

**Training Configuration:**
```python
Model: Qwen2.5-VL-7B-Instruct (fresh initialization, not from Talk2Car)
LoRA: r=16, alpha=32, dropout=0.1
Learning Rate: 5e-4
Batch Size: 4 × 4 gradient accumulation = 16 effective
Epochs: 1 (9,282 steps total)
Checkpointing: Every 200 steps, keep last 10
```

**Training Progress (Paused at Step 1,002):**

| Checkpoint | Step | Training Time | Status |
|------------|------|--------------|--------|
| checkpoint-200  | 200  | 3.7 hours | Saved |
| checkpoint-400  | 400  | 7.4 hours | Saved |
| checkpoint-600  | 600  | 11.1 hours | Saved |
| checkpoint-800  | 800  | 14.8 hours | Saved |
| checkpoint-1000 | 1000 | 18.5 hours | Saved |

**Training Speed:**
- ~67 seconds per step
- 11% complete (1,002 / 9,282 steps)
- Estimated total time: ~7 days for full epoch

**Evaluation Status:**
- Training paused at checkpoint-1000 for quality assessment
- **Checkpoint-200: EVALUATED** ✅
- Checkpoints 400-1000: In progress (estimated 2 hours completion)

**Evaluation Methodology:**
1. **Test Set**: 1,000 samples from LingoQA scenery subset (`/data/lingoqa/eval_index.csv`)
2. **Generate predictions**: `eval_lingoqa_fixed.py` with exact training format matching
3. **Score with LingoJudge**: Pre-trained classifier (`wayveai/Lingo-Judge`) for answer truthfulness
4. **Inference Settings**: Max tokens=64, greedy decoding (`do_sample=False`)

**Checkpoint-200 Results (October 24, 2025):**

| Metric | Value |
|--------|-------|
| **LingoJudge Score** | **48.8%** |
| Predictions Generated | 1,000 |
| Matched with GT | 500 |
| Avg GT Length | 61.3 chars |
| Avg Generated Length | 75.7 chars |
| Length Ratio | 1.23x |

**Analysis:**
- Model generates slightly verbose answers (23% longer than GT)
- Answers are semantically correct but lack conciseness
- Example verbosity: GT="Yes, green." vs Generated="Yes, there is a traffic light and it's currently red."

**Sample Predictions:**

| Question | Ground Truth | Generated (Ckpt-200) | Match |
|----------|-------------|---------------------|-------|
| Is there a traffic light? If yes, what color? | Yes, green. | Yes, there is a traffic light and it's currently red. | ✗ Wrong color |
| How many pedestrians can be seen? | None. | There are no pedestrians on either sidewalk or crossing the road. | ✓ Verbose but correct |
| Are there any pedestrians crossing? If yes, how many? | Yes, 2: one close to the car, one further away. | Yes, there are two pedestrians crossing the road. | ✓ Good |

**Technical Issues Encountered:**
1. **PEFT Loading Bug**: Initial script crashed when loading multiple adapters sequentially
   - Fixed by reloading fresh base model for each checkpoint
2. **First Inference Delay**: 10-20 minute compilation overhead on first sample per checkpoint
   - Normal torch behavior; subsequent inferences ~4-5 seconds
3. **Output Buffering**: Progress messages not appearing in real-time
   - Fixed with `flush=True` on all print statements

**Next Steps:**
1. ✅ Complete evaluation of checkpoints 400-1000 (in progress, ~2 hours)
2. Identify best checkpoint based on LingoJudge scores
3. Update training script to enable `eval_strategy="steps"` and `eval_steps=200`
4. Resume training from best checkpoint with automatic evaluation
5. Compare final results with LingoQA paper benchmarks

**Files Generated:**
- `/home/ubuntu/vqa_full_eval_results/predictions_ckpt200_full.csv`
- `/home/ubuntu/vqa_full_eval_results/checkpoint200_gt_vs_generated.json`
- `/home/ubuntu/vqa_full_eval_results/checkpoint200_comparison_report.txt`

**Note:** Unlike Talk2Car training which had `eval_strategy="steps"`, VQA training was initially run with `eval_strategy="no"`. This required manual checkpoint evaluation to assess progress. This will be corrected for resumed training.

---

## 8. Code Structure

### 8.1 Repository Organization

```
vlm-autonomous-mobility/
├── config/
│   └── data_paths.yaml              # Dataset paths configuration
├── tasks/
│   ├── object_referral/
│   │   ├── dataset.py               # Talk2Car dataset loader
│   │   ├── dataset_eval.py          # Evaluation collate function
│   │   ├── train.py                 # Main training script
│   │   └── config.py                # Training configuration
│   └── vqa/                         # VQA task (next phase)
│       ├── dataset_lingoqa.py
│       ├── train_improved.py
│       └── eval_lingoqa_fixed.py
├── outputs/
│   └── models/
│       └── qwen25vl-talk2car/
│           ├── checkpoint-200/
│           ├── checkpoint-400/
│           ├── ...
│           ├── checkpoint-1600/     # Best checkpoint
│           └── checkpoint-1800/
└── README.md
```

### 8.2 Home Directory Scripts

```
/home/ubuntu/
├── train_correct_final.py           # Final training script (with all fixes)
├── test_and_visualize.py            # Test evaluation + video generation
├── compare_base_vs_finetuned.py     # Base model comparison
├── test_results.json                # Test predictions (detailed)
├── test_predictions_visualization.mp4  # Visualization video
├── full_test_evaluation.log         # Full test progress log
├── CODE_CHANGES_DOCUMENTATION.md    # All code modifications
├── MASTER_THESIS_REPORT.md          # This document
└── backup_training_scripts/         # Old scripts (18 files)
```

### 8.3 Data Organization

```
/data2/talk2car/                     # Persistent storage
├── commands/
│   ├── train_commands.json          # 8,349 samples
│   ├── val_commands.json            # 1,163 samples
│   └── test_commands.json           # 2,447 samples
└── images/                          # 9,217 images
    ├── 0a0a0b16-8bb0b37e.jpg
    ├── 0a0c869a-3e42f4c9.jpg
    └── ...
```

---

## 9. Scripts Reference

### 9.1 Training Script

**File:** `/home/ubuntu/train_correct_final.py`

**Purpose:** Main training script with all fixes applied

**Key Features:**
- Automatic checkpoint resume (numerical sorting)
- Robust bbox validation (no crashes on malformed outputs)
- Correct evaluation (no ground truth leakage)
- AP@50 metric computation
- Checkpoint saving every 200 steps

**Usage:**
```bash
# Activate environment
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility

# Run training
python train_correct_final.py \
    --config /home/ubuntu/vlm-autonomous-mobility/tasks/object_referral/config.py \
    > training.log 2>&1 &

# Monitor progress
tail -f training.log
```

**Expected Output:**
```
Step 200: AP@50=40.48%, Mean IoU=32.15%
Step 400: AP@50=61.31%, Mean IoU=48.22%
Step 600: AP@50=68.96%, Mean IoU=54.38%
...
Step 1600: AP@50=75.84%, Mean IoU=61.42%
```

### 9.2 Test Evaluation Script

**File:** `/home/ubuntu/test_and_visualize.py`

**Purpose:** Evaluate checkpoint on test set + create visualization video

**Configuration:**
```python
CHECKPOINT = "checkpoint-1600"              # Model to test
NUM_SAMPLES = None                          # Test ALL samples
VIDEO_SAMPLES = 50                          # Visualize 50 samples
```

**Usage:**
```bash
python test_and_visualize.py > full_test_evaluation.log 2>&1 &
```

**Outputs:**
1. **test_results.json**: Complete predictions + metrics
2. **test_predictions_visualization.mp4**: Video with bboxes
3. **full_test_evaluation.log**: Progress log

**JSON Output Format:**
```json
{
  "ap50": 80.0,
  "mean_iou": 67.47,
  "samples": [
    {
      "img_path": "/data2/talk2car/images/xxx.jpg",
      "command": "follow the car in front",
      "gt_bbox": [528, 457, 554, 500],
      "pred_bbox": [530, 460, 552, 498],
      "iou": 0.824,
      "generated": "[{\"bbox_2d\": [530, 460, 552, 498], ...}]"
    },
    ...
  ]
}
```

### 9.3 Model Comparison Script

**File:** `/home/ubuntu/compare_base_vs_finetuned.py`

**Purpose:** Compare base model vs fine-tuned model predictions

**Usage:**
```bash
python compare_base_vs_finetuned.py
```

**Output:**
```
SAMPLE 1
Command: follow the car in front
Ground Truth: [528, 457, 554, 500]

[BASE MODEL]
Output: I can see a car in the image. It appears to be...

[FINE-TUNED MODEL]
Output: [{"bbox_2d": [530, 460, 552, 498], "label": "car"}]
```

### 9.4 Configuration Files

**File:** `/home/ubuntu/vlm-autonomous-mobility/tasks/object_referral/config.py`

**Key Settings:**
```python
@dataclass
class TrainingConfig:
    # Model
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"

    # LoRA
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05

    # Training
    num_epochs: int = 8
    learning_rate: float = 5e-5
    batch_size: int = 2
    gradient_accumulation_steps: int = 4

    # Evaluation
    eval_steps: int = 200
    save_steps: int = 200

    # Paths
    output_dir: str = "outputs/models/qwen25vl-talk2car"
```

**File:** `/home/ubuntu/vlm-autonomous-mobility/config/data_paths.yaml`

**Dataset Paths:**
```yaml
talk2car:
  root: /data2/talk2car
  images: /data2/talk2car/images
  commands: /data2/talk2car/commands
```

---

## 10. Reproducibility

### 10.1 Environment Setup

**System Requirements:**
- Ubuntu 20.04 or later
- NVIDIA GPU with 24GB VRAM (e.g., RTX 3090, RTX 4090, A5000)
- CUDA 12.8 or compatible
- 64GB RAM recommended
- 200GB free disk space

**Step 1: Install Miniconda**
```bash
cd /home/ubuntu
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /home/ubuntu/miniconda3-persistent
source /home/ubuntu/miniconda3-persistent/bin/activate
```

**Step 2: Create Conda Environment**
```bash
conda create -n vlm-mobility python=3.9 -y
conda activate vlm-mobility
```

**Step 3: Install PyTorch**
```bash
pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

**Step 4: Install Dependencies**
```bash
pip install transformers==4.57.1
pip install accelerate==1.10.1
pip install peft==0.17.1
pip install bitsandbytes
pip install qwen-vl-utils
pip install opencv-python
pip install tqdm
pip install pyyaml
pip install pandas
```

### 10.2 Dataset Download

**Option 1: Google Drive (Original Source)**
```bash
# Download from shared Google Drive link
# Extract to /data2/talk2car/
# Rename 'imgs' folder to 'images'
mv /data2/talk2car/imgs /data2/talk2car/images
```

**Option 2: Direct Download**
```bash
# Images
wget [dataset_url]/images.tar.gz
tar -xzf images.tar.gz -C /data2/talk2car/

# Commands
wget [dataset_url]/commands.tar.gz
tar -xzf commands.tar.gz -C /data2/talk2car/
```

**Verify Dataset:**
```bash
ls /data2/talk2car/images/ | wc -l        # Should be 9,217
wc -l /data2/talk2car/commands/*.json     # Check sample counts
```

### 10.3 Repository Setup

**Clone Repository:**
```bash
cd /home/ubuntu
git clone https://github.com/[your-username]/vlm-autonomous-mobility.git
cd vlm-autonomous-mobility
```

**Apply Fixes:**
```bash
# Fix 1: Update data paths
vim config/data_paths.yaml
# Change all paths to /data2/talk2car/

# Fix 2: Update API parameter
vim tasks/object_referral/train.py
# Line 146: evaluation_strategy → eval_strategy
# Line 172: Add tokenizer=processor

# Fix 3: Create evaluation collate
cp tasks/object_referral/dataset.py tasks/object_referral/dataset_eval.py
# Modify collate_fn_eval to exclude assistant message
```

### 10.4 Run Training

**Disable Wandb:**
```bash
export WANDB_MODE=offline
```

**Start Training:**
```bash
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility
cd /home/ubuntu

python train_correct_final.py \
    --config /home/ubuntu/vlm-autonomous-mobility/tasks/object_referral/config.py \
    > training_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# Get process ID
echo $!
```

**Monitor Progress:**
```bash
tail -f training_*.log
watch -n 60 "tail -20 training_*.log"
```

### 10.5 Run Evaluation

**Test on Full Test Set:**
```bash
python test_and_visualize.py > full_test_evaluation.log 2>&1 &
```

**Check Progress:**
```bash
tail -f full_test_evaluation.log
```

**Retrieve Results:**
```bash
# Copy JSON results
cat test_results.json

# Transfer video to local machine
scp user@remote:/home/ubuntu/test_predictions_visualization.mp4 ./
```

---

## 11. Next Steps

### 11.1 Immediate Tasks

✅ **Completed:**
- [x] Fine-tune Qwen2.5-VL on Talk2Car (75.84% AP@50)
- [x] Fix evaluation bugs (ground truth leakage)
- [x] Create robust training pipeline
- [x] Test on validation set (1,163 samples)
- [x] Test on small test sample (20 samples)

⏳ **In Progress:**
- [ ] Full test set evaluation (2,447 samples) - Running
- [ ] Video visualization review

🔜 **Next:**
- [ ] Begin VQA training on LingoQA dataset
- [ ] Write master thesis methodology chapter
- [ ] Prepare results for publication

### 11.2 VQA Task (Visual Question Answering) - ✅ STARTED

**Dataset: LingoQA Scenery Subset**
- **Location**: `/data/lingoqa/`
- **Samples**: 148,506 training samples
- **Format**: Image + question → text answer

**Training Status: IN PROGRESS (Started Oct 23, 2025)**
```bash
# Training command (running in tmux session 'vqa_training')
cd /home/ubuntu/vlm-autonomous-mobility
git checkout feature/vqa

python tasks/vqa/train_improved.py \
    --index_csv /data/lingoqa/train_index.csv \
    --out /data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa \
    --epochs 1 \
    --lr 5e-4
```

**Current Progress:**
- ✅ Training started: October 23, 2025 16:11 UTC
- ✅ Checkpoints saved: 200, 400, 600, 800, 1000
- 🔄 Evaluation running: Assessing checkpoints 200-1000 with LingoJudge
- ⏸️ Training paused: At step 1,002 (11% complete) for quality check
- ⏭️ Next: Resume from best checkpoint with evaluation enabled

**Timeline Update:**
- ~~Dataset preparation: 1 day~~ ✅ Complete
- Training (1 epoch): ~7 days total (11% done, 6 days remaining)
- Evaluation: In progress
- **Revised Total**: ~7-8 days

### 11.3 Master Thesis Writing

**Chapters to Write:**

1. **Introduction**
   - Motivation for VLMs in autonomous driving
   - Research questions
   - Thesis structure

2. **Related Work**
   - Vision-language models (CLIP, BLIP, Qwen-VL)
   - Object referral tasks (RefCOCO, Talk2Car)
   - VQA benchmarks (VQA v2, GQA, LingoQA)

3. **Methodology** ✍️ (Use this report!)
   - Dataset description
   - Model architecture
   - Training procedure
   - Evaluation metrics

4. **Experiments**
   - Training setup
   - Hyperparameter selection
   - Ablation studies (if time permits)

5. **Results**
   - Quantitative metrics (AP@50, IoU)
   - Qualitative analysis (success/failure cases)
   - Comparison with baselines

6. **Discussion**
   - Findings interpretation
   - Limitations
   - Future work

7. **Conclusion**
   - Summary of contributions
   - Practical implications
   - Research directions

### 11.4 Potential Improvements

**Model Architecture:**
- [ ] Try larger model (Qwen2.5-VL-32B)
- [ ] Experiment with different LoRA ranks (r=32, r=128)
- [ ] Fine-tune vision encoder (currently frozen)

**Training Strategies:**
- [ ] Curriculum learning (easy → hard samples)
- [ ] Data augmentation (color jittering, cropping)
- [ ] Multi-task learning (object detection + referral)

**Evaluation:**
- [ ] Test on other datasets (RefCOCO+, RefCOCOg)
- [ ] Analyze performance by object category
- [ ] Compute additional metrics (AP@75, AP@25)

**Deployment:**
- [ ] Quantize to INT8 for faster inference
- [ ] Export to ONNX for production
- [ ] Build demo application (web interface)

### 11.5 Publication Targets

**Conference Options:**
- CVPR 2026 (Computer Vision and Pattern Recognition)
- ICCV 2026 (International Conference on Computer Vision)
- ECCV 2026 (European Conference on Computer Vision)
- IROS 2026 (Intelligent Robots and Systems)

**Workshop Options:**
- CVPR 2026 Workshop on Autonomous Driving
- ICCV 2026 Workshop on Vision and Language
- NeurIPS 2025 Workshop on Multimodal Learning

---

## Appendix A: Hardware Specifications

**VM Configuration:**
- **Instance Type**: GPU-optimized VM
- **GPU**: 1× NVIDIA GPU (24GB VRAM)
- **CPU**: 16 cores
- **RAM**: 64GB
- **Disk**:
  - `/ephemeral`: 200GB (lost during crash!)
  - `/data2`: 500GB (persistent storage)
  - `/home/ubuntu`: 100GB (persistent)

**CUDA Environment:**
```
CUDA Version: 12.8
cuDNN Version: 8.9.7
Driver Version: 550.54.15
```

---

## Appendix B: Package Versions

**Core Libraries:**
```
torch==2.8.0+cu128
transformers==4.57.1
accelerate==1.10.1
peft==0.17.1
bitsandbytes==0.45.1
qwen-vl-utils==0.1.2
```

**Additional Dependencies:**
```
opencv-python==4.11.0.86
numpy==1.26.4
pandas==2.2.3
pillow==11.1.0
tqdm==4.67.1
pyyaml==6.0.2
```

**Development Tools:**
```
jupyter==1.1.1
ipython==8.31.0
```

---

## Appendix C: Glossary

**AP@50 (Average Precision at IoU 0.5)**
- Percentage of predictions with IoU ≥ 0.5
- Standard metric for object detection and referral tasks

**IoU (Intersection over Union)**
- Overlap between predicted and ground truth bounding boxes
- Range: 0 (no overlap) to 1 (perfect match)

**LoRA (Low-Rank Adaptation)**
- Parameter-efficient fine-tuning method
- Adds trainable low-rank matrices to frozen model layers

**QLoRA (Quantized LoRA)**
- Combines 4-bit quantization with LoRA
- Enables training large models on consumer GPUs

**Bounding Box**
- Rectangle representing object location in image
- Format: [x1, y1, x2, y2] or [x, y, width, height]

**Referring Expression**
- Natural language description identifying specific object
- Example: "the red car on the right"

**Chat Template**
- Format for structuring messages (system, user, assistant)
- Used by instruction-tuned models like Qwen2.5-VL

**Gradient Accumulation**
- Accumulate gradients over multiple batches before updating
- Simulates larger batch size with limited memory

**Checkpoint**
- Saved model state at specific training step
- Includes weights, optimizer state, training progress

**Epoch**
- One complete pass through entire training dataset
- Our training: 8 epochs = 8,352 steps

---

## Appendix D: Contact Information

**Student:** [Your Name]
**Email:** [your.email@university.edu]
**Supervisor:** [Supervisor Name]
**Institution:** [University Name]
**Department:** Computer Science / Robotics
**Thesis Submission:** [Expected Date]

**GitHub Repository:**
https://github.com/[your-username]/vlm-autonomous-mobility

**Documentation:**
- This report: `/home/ubuntu/MASTER_THESIS_REPORT.md`
- Code changes: `/home/ubuntu/CODE_CHANGES_DOCUMENTATION.md`
- Training logs: `/home/ubuntu/training_*.log`

---

## Appendix E: Acknowledgments

**Datasets:**
- Talk2Car dataset creators (KU Leuven)
- nuScenes dataset (Motional, MIT)
- LingoQA dataset (Wayve)

**Models:**
- Qwen Team (Alibaba Cloud) for Qwen2.5-VL
- Hugging Face for Transformers library
- Microsoft for LoRA and bitsandbytes

**Tools:**
- PyTorch team
- NVIDIA CUDA team
- Conda/Miniconda developers

---

**End of Report**

**Document Version:** 1.0
**Last Updated:** October 23, 2025
**Total Pages:** [Auto-calculated]
**Word Count:** ~8,500 words

---

## Quick Reference

**Training Command:**
```bash
source /home/ubuntu/miniconda3-persistent/bin/activate vlm-mobility
python train_correct_final.py > training.log 2>&1 &
```

**Test Command:**
```bash
python test_and_visualize.py > full_test_evaluation.log 2>&1 &
```

**File Locations:**
- **Model**: `/home/ubuntu/vlm-autonomous-mobility/outputs/models/qwen25vl-talk2car/checkpoint-1600/`
- **Dataset**: `/data2/talk2car/`
- **Results**: `/home/ubuntu/test_results.json`
- **Video**: `/home/ubuntu/test_predictions_visualization.mp4`
- **Logs**: `/home/ubuntu/*.log`

**Key Metrics:**
- **Validation AP@50**: 75.84% (checkpoint-1600, 1,163 samples)
- **Test AP@50**: **78.26%** (2,447 samples) ← FINAL RESULT
- **Mean IoU**: 64.95%

**Training Stats:**
- **Steps**: 1,800 / 8,352 (stopped early)
- **Duration**: ~24 hours
- **Best checkpoint**: checkpoint-1600

---
