# Checkpoint Evaluation Results

**Last Updated:** 2026-01-25
**Training:** LingoQA VQA with Anti-Overfitting Settings
**Status:** EVALUATION COMPLETE

---

## Summary

| Checkpoint | Steps | Score | vs Baseline | Status |
|------------|-------|-------|-------------|--------|
| checkpoint-200 | 200/3000 | **56.2%** | -4.6% | **BEST** |
| checkpoint-400 | 400/3000 | 54.4% | -6.4% | Evaluated |
| checkpoint-600 | 600/3000 | 51.8% | -9.0% | Evaluated |
| checkpoint-800 | 800/3000 | 52.8% | -8.0% | Evaluated |
| checkpoint-1000 | 1000/3000 | 54.0% | -6.8% | Evaluated |
| Paper Baseline | - | 60.8% | - | Reference |

## Key Finding
**Overfitting confirmed:** Score peaks at checkpoint-200 (56.2%) then drops to 51.8% at checkpoint-600.
Best result is early in training - model overfits to the training data after ~200 steps.

---

## Checkpoint-200 Evaluation

### Results
- **LingoJudge Score: 56.2%**
- **Paper Baseline: 60.8%**
- **Gap: 4.6%** (at only 6.7% of training)

### Interpretation
At only 200 steps (6.7% of training), the model achieves 56.2% - very promising:
- No signs of overfitting
- Model is learning generalizable features
- On track to match or exceed baseline with continued training

### Sample Predictions vs Ground Truth

```
SAMPLE 1: Is there a traffic light? If yes, what color is displayed?
PREDICTED : Yes, there is a traffic signal in the distance that is currently displaying green.
GT        : Yes, green.
RESULT    : CORRECT (more verbose)

SAMPLE 2: How many pedestrians can be seen?
PREDICTED : There is one pedestrian, a man in a black jacket and blue jeans, walking towards me on the left side of the road.
GT        : None.
RESULT    : WRONG (hallucinated pedestrian)

SAMPLE 3: What is the current action and its justification?
PREDICTED : wait for the green light to turn left, it is safe to do so because there is no traffic coming from the right.
GT        : The car starts and moves right, because the vehicle in front is pulling away at the green traffic light and then it needs to go around the construction sign on the left of the road.
RESULT    : WRONG (different action interpretation)

SAMPLE 4: Are there any pedestrian crossing ahead?
PREDICTED : No, there is no pedestrian crossing in my lane or ahead of me.
GT        : There is no pedestrian crossing visible ahead.
RESULT    : CORRECT

SAMPLE 5: How many motorcyclists can be seen?
PREDICTED : There is one motorcyclist visible in the image, who is stopped at a traffic light.
GT        : There is one motorcyclist behind the truck on the opposite lane.
RESULT    : CORRECT (count matches)

SAMPLE 6: Are there any pedestrians crossing the road? If yes, how many?
PREDICTED : Yes, there is one pedestrian crossing the zebra crossing ahead of me.
GT        : Yes, 2: one close to the car, one further away.
RESULT    : PARTIAL (found 1 of 2)

SAMPLE 7: How many cyclists are on the road?
PREDICTED : There is one cyclist on the left side of the road.
GT        : There is no cyclist on the road.
RESULT    : WRONG (hallucinated cyclist)

SAMPLE 8: Is there a dedicated cycle lane?
PREDICTED : Yes, there is a cycle lane in this direction.
GT        : Yes, there is a dedicated cycle lane on the left.
RESULT    : CORRECT

SAMPLE 9: What is the current action and its justification?
PREDICTED : Accelerate, it is safe to do so because there are no obstacles ahead.
GT        : Cautiously proceeding straight with a slight deceleration, there is a jaywalker on the road but he is almost done and we have a priority.
RESULT    : WRONG (different action)

SAMPLE 10: Is there traffic in your lane?
PREDICTED : No, there is no traffic in my lane.
GT        : No.
RESULT    : CORRECT
```

### Observations
1. **Verbose answers:** Model gives detailed answers vs GT's concise ones
2. **Hallucinations:** Some false positives (seeing objects not present)
3. **Action questions:** Most challenging category
4. **Yes/No questions:** Generally accurate
5. **Counting:** Sometimes misses objects

---

## Training Configuration Used

### Anti-Overfitting Settings
| Parameter | Value | Purpose |
|-----------|-------|---------|
| Learning Rate | 2e-5 | 25x lower than original (prevents gradient explosion) |
| Weight Decay | 0.01 | L2 regularization |
| LoRA Dropout | 0.1 | Sparsity regularization |
| LoRA Rank | 16 | Increased capacity for larger dataset |
| LoRA Alpha | 32 | Scaling factor |
| Warmup Ratio | 0.03 | Gradual start (90 steps) |
| LR Scheduler | Cosine | Smooth decay |
| Max Grad Norm | 1.0 | Gradient clipping |

### Dataset
| Split | Samples | Unique Clips |
|-------|---------|--------------|
| Scenery | 148,506 | 3,508 |
| Action | 265,323 | 24,491 |
| **Total** | **413,829** | **~28,000** |

### Training Progress
- **Checkpoint interval:** Every 200 steps
- **Total steps:** 3,000
- **Training stopped at:** Step ~309 (for evaluation)
- **Resume from:** checkpoint-200

---

## Files

| File | Description |
|------|-------------|
| `/extra-volume-300gb/models/qwen25vl-3b-lingoqa-combined/checkpoint-200/` | Model checkpoint |
| `/extra-volume-300gb/models/qwen25vl-3b-lingoqa-combined/checkpoint-200_predictions.csv` | Predictions (1000 samples) |
| `/extra-volume-300gb/models/qwen25vl-3b-lingoqa-combined/training_config.json` | Training configuration |

---

## Next Steps

1. Resume training from checkpoint-200
2. Continue to step 3000
3. Evaluate checkpoints: 400, 600, 800, 1000, etc.
4. Find optimal stopping point
5. Compare final score with paper baseline (60.8%)
