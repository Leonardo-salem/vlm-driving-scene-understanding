# LingoQA Deep-Dive: Paper + Repo Analysis

**Date**: 2026-02-06
**Purpose**: Understand LingoQA evaluation protocol to beat SOTA on VQA task

---

## 1. SOTA Scores to Beat

| Model | Frames | Lingo-Judge (%) |
|-------|--------|-----------------|
| Human (multi-frame) | 5 | **96.6** |
| Human (single-frame) | 1 | 81.8 |
| **LingoQA Baseline (Vicuna-1.5-7B)** | **5** | **60.8** |
| GPT-4V (zero-shot) | 5 | 59.6 |
| LLaVA (fine-tuned, single) | 1 | 59.0 |
| Fine-tuned, no pre-training | 5 | 56.6 |

**Gap to human: 35.8 points. Current SOTA is only 60.8%. Huge room for improvement.**

---

## 2. Dataset Structure

- Each sample = **4-second driving clip at 1 Hz = 5 frames** (0.jpg to 4.jpg)
- Front-facing camera, anonymized (faces/plates blurred)
- Original resolution squashed to **224x224** in the paper baseline
- **Our advantage**: Qwen2.5-VL/Qwen3-VL handle dynamic resolution natively (no 224x224 constraint)

### Training Data Composition

| Subset | Scenarios | QA Pairs | QA/Scenario | Focus |
|--------|-----------|----------|-------------|-------|
| Action | 24,577 | 267,800 | ~10.9 | action, justification |
| Scenery | 3,500 | 152,500 | ~43.6 | description, localization, counting |
| **Combined** | **28,077** | **420,300** | -- | **all 9 competencies** |

**Critical**: Both subsets needed. Action-only = 53.8%, Scenery-only = 55.4%, Combined = 60.8%

### Evaluation Test Set

- **500 human-generated questions** (NOT GPT-generated) across 100 video clips
- **2 diverse reference answers per question** (1,000 total answers)
- Written by 20+ different evaluators across multiple labeling rounds
- Covers 9 competencies: action, justification, attention, identification, localisation, description, counting, anticipation, counterfactual reasoning

---

## 3. Lingo-Judge Evaluation: Exact Protocol

### Model
- **Architecture**: DeBERTa-V3-Base (microsoft/deberta-v3-base) with LoRA
- **HuggingFace**: wayveai/Lingo-Judge
- **Task**: Binary classification (single logit output, num_labels=1)
- **Accuracy**: 95.0% agreement with humans (beats GPT-4's 90.6%)

### Input Format (EXACT)

    [CLS]
    Question: {question}
    Answer: {reference_answer}
    Student: {model_prediction}

### Preprocessing
- **Questions**: NOT preprocessed (kept as-is)
- **Answers + Predictions**: str(x).lower().lstrip().rstrip() only

### Tokenization
- DeBERTa V2 SentencePiece tokenizer
- max_length=128, padding=True, truncation=True

### Scoring
1. For each question, model produces one logit per reference answer
2. **Take max logit across all references**: S = max(logit_ref1, logit_ref2)
3. **Threshold**: logit > 0.0 (equivalent to sigmoid > 0.5) = classified as correct
4. **Final accuracy** = correct_count / 500

### Style Bias (IMPORTANT)
Lingo-Judge has a **style bias** toward concise, human-style answers:
- LingoQA-style answers: **89.50% internal accuracy**
- FUYU-style (verbose) answers: **64.89% internal accuracy**
- Average reference answer length: **~17 words**

**Implication**: Train models to produce concise, direct answers. Verbose outputs will be penalized.

---

## 4. Frame Count Ablation

| Frames | Lingo-Judge (%) | Delta |
|--------|-----------------|-------|
| 1 | 57.0 | baseline |
| 3 | 59.8 | +2.8 |
| **5** | **60.8** | **+3.8** |
| 7 | 60.6 | +3.6 (slight degradation) |

**5 frames is optimal.** Our code already uses 5 frames. CORRECT.

---

## 5. Our Current Code Assessment

### CORRECT (no changes needed)

| Component | Status |
|-----------|--------|
| convert_lingoqa.py: 5 frames per sample | Correct |
| convert_lingoqa.py: Multi-image tags | Correct (late-fusion approach) |
| convert_lingoqa.py: Both action+scenery combined | Correct |
| convert_lingoqa.py: Test set deduplicated to 500 Qs | Correct |
| convert_lingoqa.py: 2 refs per test question | Correct |
| eval_vqa.py: LingoJudge input format | Matches official code |
| eval_vqa.py: Preprocessing (lowercase + strip) | Matches official |
| eval_vqa.py: Multi-ref max-logit scoring | Matches Equation 1 |
| eval_vqa.py: Threshold logit > 0.0 | Matches official |
| eval_vqa.py: Tokenizer max_length=128 | Matches official |
| dataset_info.json: VQA datasets registered | Correct |

### NEEDS ATTENTION

| Issue | Details | Action |
|-------|---------|--------|
| **cutoff_len: 2048** | 5 images in Qwen-VL generate ~1300-1800 vision tokens. With question + answer, may exceed 2048. | **Increase to 4096 for VQA configs** |
| **Answer style** | LingoJudge rewards concise (~17 word) answers. Model may produce verbose outputs. | **Add system prompt for concise answers** |
| **No train_with_eval_vqa.py** | Only grounding training script exists | **Create it** |
| **Inference pipeline for test set** | Need to run inference on 500 test Qs and export CSV matching official format | **Build into train_with_eval_vqa.py** |
| **Secondary metrics use only first ref** | BLEU/ROUGE computed against refs[0] only | Minor -- document but acceptable |

---

## 6. Strategic Advantages We Have Over the Baseline

1. **Better vision encoder**: Qwen2.5-VL uses a 675M-param ViT (vs CLIP ViT in baseline). Better feature extraction.
2. **Native dynamic resolution**: Qwen2.5-VL processes images at their native resolution, not squashed to 224x224. Better for reading signs, counting objects, identifying details.
3. **Stronger LLM backbone**: Even Qwen2.5-VL-3B has better instruction following than Vicuna-1.5-7B. Qwen3-VL-8B should be significantly stronger.
4. **Native multi-image support**: Qwen-VL models handle multiple images natively (late fusion by design), which is the optimal fusion strategy per the paper.
5. **No pre-training needed**: The baseline needed a 20-hour GQA/SVIT pre-training stage. Without it, they got 56.6%. Our models already have strong vision-language alignment -- fine-tuning alone should work well.

---

## 7. Recommendations for Beating SOTA

### Training
1. **Use all training data**: Action (267K) + Scenery (152K) combined -- already done
2. **Increase cutoff_len to 4096** for VQA configs (5 images need more tokens)
3. **Add conciseness signal**: Consider a system prompt like: "Answer concisely in 1-2 sentences."
4. **Equal-weight sampling**: The paper used equal weight between action and scenery subsets
5. **Monitor training carefully**: Our config has 2 epochs (~49K steps with effective batch 16). The paper used 10K steps with batch 8. Monitor for overfitting.

### Evaluation
6. **Run official benchmark script**: After inference, export to CSV format and run benchmark/evaluate.py from the official repo as a sanity check
7. **Compute Lingo-Judge on val set during training** (in train_with_eval_vqa.py) to track progress and early stop

### Answer Quality
8. **Target ~17 word answers**: Train to match reference style
9. **Avoid verbose preambles**: No "Based on the image, I can see that..." -- just answer directly
10. **Handle all 9 competencies**: Ensure model doesn't overfit to action/justification (most common) at expense of counting/localization (harder)

---

## 8. LingoQA Paper Training Details (for reference)

### Two-Stage Recipe (their baseline)
- **Stage 1 (pre-training)**: 100K steps, batch 6, lr 5e-5, cosine, bf16, on GQA + SVIT
- **Stage 2 (fine-tuning)**: 10K steps, batch 8, lr 5e-5, cosine, bf16, on LingoQA action+scenery
- Both stages: warmup 1K steps, weight decay 0.1
- Hardware: 8x A100-80GB

### Our Approach
- **Skip Stage 1**: Qwen2.5-VL/Qwen3-VL already have strong vision-language alignment
- **Fine-tune directly on LingoQA**: QLoRA with lr 1e-4, cosine scheduler
- The "no pre-training" ablation got 56.6% -- only 4.2 points below full pipeline

---

## 9. Question Competencies (9 categories)

| Competency | Description | Example |
|-----------|-------------|---------|
| Action | What the vehicle is doing | "What is the current driving action?" |
| Justification | Why the action is taken | "Why is the car slowing down?" |
| Attention | What should be attended to | "What should the driver pay attention to?" |
| Identification | Identifying objects | "What type of vehicle is in front?" |
| Localisation | Spatial positioning | "Where is the cyclist relative to the car?" |
| Description | Visual characteristics | "Describe the road layout at this junction" |
| Counting | Quantity assessment | "How many pedestrians are crossing?" |
| Anticipation | Prediction capabilities | "What is likely to happen next?" |
| Reasoning | Counterfactual reasoning | "What would happen if the light turned green?" |

---

## 10. Official Evaluation Reproduction

To run the official benchmark:
1. Generate predictions for all 500 test questions
2. Export CSV with columns: question_id, segment_id, answer
3. Clone the repo and run: python benchmark/evaluate.py --predictions_path predictions.csv
4. The script downloads the test parquet, merges predictions with references, runs Lingo-Judge, reports accuracy

The official repo is cloned locally at: /tmp/.../scratchpad/LingoQA/
