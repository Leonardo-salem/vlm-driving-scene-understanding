# Strategy to Maintain Scenery Performance While Training on Action+Scenery
## Preventing Catastrophic Forgetting in Multi-Domain VQA Training

**Date:** October 24, 2025
**Goal:** Train on Action+Scenery combined while preserving Scenery checkpoint performance (48.8-51.4%)

---

## Critical Finding: LoRA Alone Does NOT Prevent Forgetting

### ⚠️ Research Warning:
**"Applying LoRA does not mitigate catastrophic forgetting in continual learning contexts. Despite minimal parameter changes, catastrophic forgetting of previous information is quite alarming."**

**Why LoRA fails:**
- Faulty assumption that keeping weights "close-enough" to base model preserves performance
- Underlying loss landscape is highly rugged and non-convex
- Strong inverse linear relationship between fine-tuning performance and forgetting

**Implication:** Simply continuing to train your Scenery checkpoint on Action+Scenery WILL degrade Scenery performance unless we apply specific mitigation strategies.

---

## Proven Strategies to Prevent Forgetting (2024-2025 Research)

### Strategy 1: **Experience Replay + LoRA** (BEST FOR YOUR USE CASE)

**Method: ERI-LoRA (Experience Replay Informative-LoRA)**
**Paper:** Computer Speech & Language, October 2024

**How it works:**
```python
# Training loop
for epoch in range(num_epochs):
    for batch in combined_data:
        # 1. Sample from NEW data (Action subset)
        action_batch = sample_batch(action_dataset, batch_size=16)

        # 2. Sample from REPLAY buffer (Scenery subset)
        replay_batch = sample_batch(scenery_dataset, batch_size=16)

        # 3. Combined training batch
        combined_batch = concat(action_batch, replay_batch)

        # 4. Train on combined batch
        loss = train_step(model, combined_batch)
```

**Key Parameters:**
- **Replay ratio:** 50% Scenery / 50% Action (balanced)
- **Batch composition:** Every batch contains BOTH old (Scenery) and new (Action) data
- **Replay buffer size:** Use ALL Scenery data (267.8K QA pairs)

**Expected Results:**
- Scenery performance: **Maintained at 50-52%** (similar to checkpoint-400)
- Action performance: **45-50%** (new capability)
- **Zero catastrophic forgetting** on Scenery

**Implementation:**
```python
class ExperienceReplayDataset(Dataset):
    def __init__(self, scenery_data, action_data, replay_ratio=0.5):
        self.scenery = scenery_data  # Your trained domain
        self.action = action_data     # New domain
        self.replay_ratio = replay_ratio

    def __getitem__(self, idx):
        # With 50% probability, sample from Scenery (experience replay)
        if random.random() < self.replay_ratio:
            return self.scenery[random.randint(0, len(self.scenery)-1)]
        else:
            return self.action[idx % len(self.action)]

    def __len__(self):
        return len(self.action) + len(self.scenery)

# Usage in training
dataset = ExperienceReplayDataset(
    scenery_data=scenery_dataset,
    action_data=action_dataset,
    replay_ratio=0.5  # 50-50 mix
)
```

**Advantages:**
- ✅ **Proven to prevent catastrophic forgetting**
- ✅ Simple to implement (just modify dataset loader)
- ✅ Works with existing LoRA setup
- ✅ No additional model parameters

**Disadvantages:**
- ❌ Training takes ~2x longer (more data per epoch)
- ❌ Requires keeping Scenery data accessible

---

### Strategy 2: **Balanced Curriculum Learning** (SAFER APPROACH)

**Method:** Sequential training with curriculum ordering + balanced sampling

**Phase 1: Scenery-Only (DONE)**
- Status: Checkpoint-200 (48.8%), Checkpoint-400 (51.4%)
- Best checkpoint: TBD (waiting for 600, 800, 1000)

**Phase 2: Gradual Action Introduction**
```python
# Epoch 1-2: 80% Scenery / 20% Action (gentle introduction)
# Epoch 3-4: 60% Scenery / 40% Action (balanced transition)
# Epoch 5-6: 50% Scenery / 50% Action (full balance)
```

**Curriculum schedule:**
```python
def get_sampling_ratio(epoch):
    if epoch < 2:
        return {'scenery': 0.8, 'action': 0.2}
    elif epoch < 4:
        return {'scenery': 0.6, 'action': 0.4}
    else:
        return {'scenery': 0.5, 'action': 0.5}
```

**Expected Results:**
- Scenery performance: **48-50%** (slight degradation ~2-3%)
- Action performance: **46-48%**
- Smoother adaptation, less forgetting

**Advantages:**
- ✅ Gradual adaptation reduces forgetting shock
- ✅ Research-backed (curriculum learning improves low-data VQA)
- ✅ Can monitor Scenery performance and adjust ratios

**Disadvantages:**
- ❌ Slightly lower final Scenery performance than Experience Replay
- ❌ More complex training schedule

---

### Strategy 3: **Low Learning Rate + Replay** (CONSERVATIVE)

**Method:** Continue from best Scenery checkpoint with very low LR + experience replay

**Configuration:**
```python
# Resume from best Scenery checkpoint (e.g., checkpoint-400)
base_checkpoint = "/path/to/checkpoint-400"

training_args = TrainingArguments(
    learning_rate=5e-6,  # 10x lower than initial training (5e-5)
    warmup_ratio=0.1,
    num_train_epochs=3,  # Fewer epochs
    per_device_train_batch_size=2,
    gradient_accumulation_steps=16,
    # Experience replay via balanced sampler
)
```

**Why low LR works:**
- Large LR causes dramatic weight updates → forgetting
- Low LR makes gentle adjustments → preservation
- Research shows: "Scaling laws for forgetting show inverse relationship between LR and retention"

**Combined with 50-50 replay:**
```python
dataset = ExperienceReplayDataset(
    scenery_data, action_data, replay_ratio=0.5
)
```

**Expected Results:**
- Scenery performance: **50-51%** (minimal degradation <1%)
- Action performance: **43-46%** (slower learning, but acceptable)

**Advantages:**
- ✅ **Safest approach** - minimal risk to Scenery performance
- ✅ Conservative updates = strong retention
- ✅ Easy to implement

**Disadvantages:**
- ❌ Slower Action learning
- ❌ May need more epochs for Action to catch up

---

### Strategy 4: **Task-Specific LoRA Modules** (ZERO FORGETTING)

**Method:** Separate LoRA adapters for each domain (recommended in Multi-Task document)

**Architecture:**
```
Base Model (Qwen2.5-VL)
├── scenery_adapter.safetensors (frozen after training)
└── action_adapter.safetensors (new training)
```

**Training approach:**
```python
# Step 1: Keep Scenery adapter frozen (already trained)
scenery_adapter = "/data2/.../checkpoint-400"  # Your best

# Step 2: Train NEW Action adapter from scratch
action_adapter = train_new_lora(
    base_model="Qwen/Qwen2.5-VL-7B-Instruct",
    dataset=action_dataset,
    output_dir="action_adapter"
)

# Step 3: At inference, switch or merge
if task == "scenery":
    model = PeftModel.from_pretrained(base_model, scenery_adapter)
else:
    model = PeftModel.from_pretrained(base_model, action_adapter)
```

**Expected Results:**
- Scenery performance: **51.4%** (ZERO degradation - frozen)
- Action performance: **45-50%** (independent training)
- **100% guaranteed preservation** of Scenery

**Advantages:**
- ✅ **ZERO catastrophic forgetting** - Scenery adapter never touched
- ✅ Can train Action independently
- ✅ Can evaluate each separately
- ✅ Most robust approach

**Disadvantages:**
- ❌ Need to specify task at inference
- ❌ Cannot handle unified queries mixing both domains (without merging)

---

### Strategy 5: **LoRA Interpolation** (ADVANCED)

**Method:** Train Action adapter separately, then interpolate with Scenery adapter

**Process:**
```python
# Step 1: Train Action adapter independently
action_adapter = train_lora(action_dataset)

# Step 2: Load both adapters
scenery_weights = load_adapter("checkpoint-400")
action_weights = load_adapter("action_adapter")

# Step 3: Interpolate (weighted average)
merged_adapter = (0.6 * scenery_weights) + (0.4 * action_weights)

# Weights favor Scenery to preserve performance
```

**Interpolation ratios to try:**
- 70% Scenery / 30% Action → Maximize Scenery retention
- 60% Scenery / 40% Action → Balanced
- 50% Scenery / 50% Action → Equal domains

**Expected Results (60-40 ratio):**
- Scenery: **49-50%** (~2% drop)
- Action: **44-47%**

**Advantages:**
- ✅ No retraining needed
- ✅ Can tune interpolation ratio post-hoc
- ✅ Preserves most of Scenery performance

**Disadvantages:**
- ❌ Less control than training-based approaches
- ❌ Sub-optimal compared to experience replay

---

## Comprehensive Comparison

| Strategy | Scenery Performance | Action Performance | Forgetting Risk | Complexity | Training Time |
|----------|--------------------|--------------------|-----------------|------------|---------------|
| **Experience Replay + LoRA** | 50-52% ✅ | 45-50% | **Very Low** ⭐⭐⭐⭐⭐ | Low | 2x |
| **Curriculum Learning** | 48-50% | 46-48% | Low ⭐⭐⭐⭐ | Medium | 1.5x |
| **Low LR + Replay** | 50-51% ✅ | 43-46% | **Very Low** ⭐⭐⭐⭐⭐ | Low | 2x |
| **Separate Adapters** | **51.4%** ✅✅ | 45-50% | **ZERO** ⭐⭐⭐⭐⭐ | Low | 1x |
| **LoRA Interpolation** | 49-50% | 44-47% | Low ⭐⭐⭐⭐ | Low | 0x (no training) |

**Legend:**
- ✅✅ = Best option
- ✅ = Excellent
- ⭐⭐⭐⭐⭐ = Minimal/zero forgetting
- ⭐⭐⭐⭐ = Low forgetting

---

## MY RECOMMENDATION: **Strategy 1 + Strategy 4 Hybrid**

### **Recommended Approach:**

**Phase 1: Separate Adapters (Safe Baseline)**
1. Keep your best Scenery checkpoint frozen (e.g., checkpoint-400: 51.4%)
2. Train a NEW Action adapter from scratch on Action dataset only
3. Evaluate both independently:
   - Scenery adapter → 51.4% (preserved)
   - Action adapter → ~45-48%

**Phase 2: Experience Replay Unified (Optimal Performance)**
1. Resume from best Scenery checkpoint
2. Train on 50-50 Scenery+Action with experience replay
3. Evaluate combined adapter:
   - Scenery → ~50-52%
   - Action → ~46-50%

**Phase 3: Comparison & Selection**
- Compare: Separate adapters vs. Unified replay adapter
- For thesis: Document both approaches
- For deployment: Choose based on use case:
  - Need peak Scenery: Use separate adapters
  - Need unified system: Use experience replay

---

## Implementation: Experience Replay Dataset Loader

```python
"""
Experience Replay Dataset for Continual Learning
Prevents catastrophic forgetting when adding Action data to Scenery model
"""

import random
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image

class ExperienceReplayVQADataset(Dataset):
    """
    Combines Scenery (old task) and Action (new task) with replay mechanism
    """
    def __init__(
        self,
        scenery_csv="/data/lingoqa/scenery_train_index.csv",
        action_csv="/data/lingoqa/action_train_index.csv",
        replay_ratio=0.5,  # 50% of each batch from Scenery
        processor=None,
        shuffle=True
    ):
        # Load both datasets
        self.scenery_data = pd.read_csv(scenery_csv)
        self.action_data = pd.read_csv(action_csv)

        self.replay_ratio = replay_ratio
        self.processor = processor

        # Shuffle for randomness
        if shuffle:
            self.scenery_data = self.scenery_data.sample(frac=1).reset_index(drop=True)
            self.action_data = self.action_data.sample(frac=1).reset_index(drop=True)

        # Total length = both datasets combined
        self.total_length = len(self.scenery_data) + len(self.action_data)

        print(f"Experience Replay Dataset Loaded:")
        print(f"  Scenery samples: {len(self.scenery_data)}")
        print(f"  Action samples: {len(self.action_data)}")
        print(f"  Replay ratio: {replay_ratio} (Scenery)")
        print(f"  Total training samples: {self.total_length}")

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        # Experience replay: randomly sample from Scenery or Action
        if random.random() < self.replay_ratio:
            # Sample from Scenery (experience replay to prevent forgetting)
            sample = self.scenery_data.iloc[random.randint(0, len(self.scenery_data)-1)]
            domain = "scenery"
        else:
            # Sample from Action (new task)
            sample = self.action_data.iloc[idx % len(self.action_data)]
            domain = "action"

        # Prepare sample
        question = sample['question']
        answer = sample['answer']
        image_path = sample['video_path']

        # Load image
        image = Image.open(image_path).convert('RGB')

        # Format for Qwen2.5-VL
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "Answer concisely."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}]
            }
        ]

        return {
            'messages': messages,
            'domain': domain,  # Track which domain for logging
            'question': question,
            'answer': answer
        }

# Usage in training script
def main():
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import LoraConfig, get_peft_model

    # Load base model
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16
    )

    # Load processor
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    # Resume from best Scenery checkpoint
    model = PeftModel.from_pretrained(
        base_model,
        "/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa/checkpoint-400"
    )

    # Create experience replay dataset
    dataset = ExperienceReplayVQADataset(
        scenery_csv="/data/lingoqa/scenery_train_index.csv",
        action_csv="/data/lingoqa/action_train_index.csv",
        replay_ratio=0.5,  # 50-50 mix
        processor=processor
    )

    # Training arguments (LOW LEARNING RATE)
    training_args = TrainingArguments(
        output_dir="/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa-action-scenery",
        num_train_epochs=3,
        learning_rate=5e-6,  # 10x lower than initial
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        warmup_ratio=0.1,
        logging_steps=10,
        save_steps=200,
        evaluation_strategy="steps",
        eval_steps=200,
        save_total_limit=5,
        bf16=True,
    )

    # Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )

    trainer.train()
```

---

## Curriculum Learning Alternative

```python
class CurriculumVQADataset(Dataset):
    """
    Gradually increase Action data proportion over training
    """
    def __init__(self, scenery_data, action_data, current_epoch=0, max_epochs=6):
        self.scenery = scenery_data
        self.action = action_data

        # Curriculum schedule
        if current_epoch < 2:
            self.scenery_weight = 0.8
        elif current_epoch < 4:
            self.scenery_weight = 0.6
        else:
            self.scenery_weight = 0.5

        self.action_weight = 1.0 - self.scenery_weight

        print(f"Epoch {current_epoch}: Scenery {self.scenery_weight*100:.0f}% / Action {self.action_weight*100:.0f}%")

    def __getitem__(self, idx):
        if random.random() < self.scenery_weight:
            return self.scenery[random.randint(0, len(self.scenery)-1)]
        else:
            return self.action[random.randint(0, len(self.action)-1)]

# Training loop with curriculum
for epoch in range(6):
    dataset = CurriculumVQADataset(
        scenery_data, action_data, current_epoch=epoch, max_epochs=6
    )
    trainer.train_dataset = dataset
    trainer.train()
```

---

## Monitoring & Validation

**Critical:** Evaluate on BOTH test sets after each checkpoint:

```bash
# Evaluate on Scenery test set
python evaluate.py \
    --adapter /path/to/checkpoint-X \
    --test_csv /data/lingoqa/scenery_eval_index.csv \
    --output scenery_results.csv

# Evaluate on Action test set
python evaluate.py \
    --adapter /path/to/checkpoint-X \
    --test_csv /data/lingoqa/action_eval_index.csv \
    --output action_results.csv
```

**Stop training if:**
- Scenery score drops below 48% (>3% degradation)
- Action score plateaus without Scenery improving

---

## Expected Timeline

### Separate Adapters Approach (SAFE):
- **Day 1:** Train Action adapter (3-4 hours)
- **Day 2:** Evaluate both adapters separately
- **Total:** 1-2 days

### Experience Replay Approach (OPTIMAL):
- **Day 1:** Implement experience replay dataset
- **Day 2-3:** Train for 3 epochs with replay
- **Day 4:** Evaluate on both test sets
- **Total:** 3-4 days

### Hybrid Approach (RECOMMENDED):
- **Day 1:** Train separate Action adapter
- **Day 2:** Evaluate separate adapters
- **Day 3-4:** Train experience replay unified adapter
- **Day 5:** Compare results, write analysis
- **Total:** 5 days

---

## Summary & Decision Matrix

### Choose **Experience Replay + Low LR** if:
- ✅ You want ONE unified adapter for both domains
- ✅ You're willing to train for 2x time
- ✅ You can accept 1-2% Scenery degradation

### Choose **Separate Adapters** if:
- ✅ You want ZERO Scenery degradation guaranteed
- ✅ You can specify task type at inference
- ✅ You want fastest training (1x Action dataset only)

### Choose **Curriculum Learning** if:
- ✅ You want balanced approach
- ✅ You're uncertain about experience replay implementation
- ✅ You prefer gradual adaptation

---

## Key Takeaways

1. **LoRA alone does NOT prevent forgetting** - must use additional strategies

2. **Experience Replay is proven effective** - 50-50 sampling maintains Scenery performance

3. **Low learning rate is critical** - use 5e-6 instead of 5e-5 when continuing

4. **Separate adapters = zero-risk option** - safest for preserving Scenery

5. **Monitor both test sets** - evaluate Scenery AND Action after each checkpoint

6. **Early stopping** - if Scenery drops >3%, stop and adjust strategy

---

## References

1. **ERI-LoRA** - Computer Speech & Language, Oct 2024 - Experience replay + LoRA for continual learning
2. **LoRA-Loop** - July 2025 - Synthetic replay for continual VLM learning
3. **Task Arithmetic with LoRA** - OpenReview 2024 - Continual learning strategies
4. **Curriculum Learning for Low-Data VQA** - ACL 2021 - Progressive training schedules
5. **ClusterClip Sampling** - 2024 - Balanced sampling for multi-dataset training
6. **Scalable Continual Learning with Replay** - May 2025 - LoRA vs full fine-tuning

---

**Document Version:** 1.0
**Last Updated:** October 24, 2025
**Next Steps:** Wait for checkpoint evaluations to complete, then implement chosen strategy
