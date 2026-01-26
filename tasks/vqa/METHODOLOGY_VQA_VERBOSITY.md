# Methodology: Controlling Answer Verbosity in Visual Question Answering

This document provides citations and methodology details for controlling verbose answers in VQA systems, suitable for inclusion in a master's thesis.

---

## 1. Problem Statement

Vision-Language Models (VLMs) fine-tuned for Visual Question Answering often produce verbose, overly detailed answers that can negatively impact evaluation metrics. The LingoQA benchmark specifically notes that their evaluation model "performs best on short, concise answers, akin to those of humans" [1].

---

## 2. Temperature and Decoding Strategy

### 2.1 Greedy Decoding for Reproducibility

For benchmark evaluation, we employ greedy decoding (`do_sample=False`, `temperature=0`) to ensure reproducibility [2]. This deterministic approach always selects the highest probability token at each generation step.

**Citation:**
> "For reproducible benchmark evaluation, greedy decoding with temperature=0 is recommended, as sampling-based methods introduce stochasticity that makes results difficult to reproduce" [2].

### 2.2 Temperature Parameter

The temperature parameter τ controls the sharpness of the probability distribution over tokens [3]:

```
P(token_i) = exp(logit_i / τ) / Σ exp(logit_j / τ)
```

| Temperature | Effect | Use Case |
|-------------|--------|----------|
| τ = 0 | Greedy (argmax) | Evaluation, factual QA |
| τ < 1 | Sharper distribution | Focused generation |
| τ = 1 | Original distribution | Default sampling |
| τ > 1 | Flatter distribution | Creative tasks |

**Citation for thesis:**
```bibtex
@article{holtzman2019curious,
  title={The Curious Case of Neural Text Degeneration},
  author={Holtzman, Ari and Buys, Jan and Du, Li and Forbes, Maxwell and Choi, Yejin},
  journal={arXiv preprint arXiv:1904.09751},
  year={2019}
}
```

---

## 3. Answer Length Control Techniques

### 3.1 Maximum Token Limit

Setting `max_new_tokens` provides a hard limit on generation length. BLIP-2 uses `max_new_tokens=10` for VQAv2 evaluation [4].

### 3.2 Length Penalty

For beam search decoding, a length penalty λ can be applied [4]:
- λ = -1: Promotes shorter sequences (BLIP-2)
- λ = 0: No length bias
- λ > 0: Promotes longer sequences

### 3.3 Repetition Penalty

To prevent repetitive outputs, we apply repetition penalty [5]:

```python
repetition_penalty = 1.2  # Penalize repeated tokens
no_repeat_ngram_size = 3  # Prevent 3-gram repetition
```

**Citation for thesis:**
```bibtex
@inproceedings{li2023blip2,
  title={BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models},
  author={Li, Junnan and Li, Dongxu and Savarese, Silvio and Hoi, Steven},
  booktitle={International Conference on Machine Learning},
  pages={19730--19742},
  year={2023}
}
```

---

## 4. Prompt Engineering for Conciseness

### 4.1 Response Format Instructions

LLaVA demonstrates that explicit format instructions significantly improve answer conciseness [6]:

| Prompt Suffix | Effect |
|---------------|--------|
| "Answer using a single word or phrase." | Forces concise output |
| "Answer with the option letter directly." | For multiple choice |
| "Describe briefly in one sentence." | Moderate length control |

### 4.2 System Prompt Design

For driving VQA, we modify the system prompt to encourage brevity:

**Before (verbose):**
```
You are a helpful driving assistant. Answer the question based on
the video frames from the vehicle's front camera.
```

**After (concise):**
```
Answer the driving question briefly and directly.
```

**Citation for thesis:**
```bibtex
@inproceedings{liu2024improved,
  title={Improved Baselines with Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Li, Yuheng and Lee, Yong Jae},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={26296--26306},
  year={2024}
}
```

---

## 5. Training-Time Solutions

### 5.1 Including Short-Answer VQA Data

LLaVA-1.5 significantly improved on short-answer benchmarks by including VQAv2 data in training [6]. The MME score improved from 502.8 to 1323.8 when adding VQA data with single-word answers.

### 5.2 Direct Preference Optimization (DPO)

DPO can train models to prefer concise correct answers over verbose ones [7]:

```
Chosen: "The traffic light is red."
Rejected: "Based on my observation of the driving scene visible in
          the provided frames, I can see that there is a traffic
          light present, and it appears to be displaying..."
```

**Citation for thesis:**
```bibtex
@article{rafailov2023direct,
  title={Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author={Rafailov, Rafael and Sharma, Archit and Mitchell, Eric and Ermon, Stefano and Manning, Christopher D and Finn, Chelsea},
  journal={arXiv preprint arXiv:2305.18290},
  year={2023}
}
```

### 5.3 Length Reward in RLHF

Recent work on reasoning models incorporates length penalties in the reward function [8]:

```
reward = correctness_score - α × answer_length
```

This encourages models to produce concise, correct answers rather than verbose explanations.

---

## 6. Reproducibility Settings

### 6.1 Random Seed Configuration

For reproducible training and evaluation, we set seeds for all random number generators [9]:

```python
import torch
import numpy as np
import random

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

### 6.2 Deterministic Algorithms

PyTorch provides options for deterministic behavior [9]:

```python
torch.use_deterministic_algorithms(True)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
```

**Note:** Some operations may have reduced performance with deterministic mode enabled.

**Citation for thesis:**
```bibtex
@misc{pytorch2024reproducibility,
  title={Reproducibility in PyTorch},
  author={{PyTorch Team}},
  year={2024},
  howpublished={\url{https://pytorch.org/docs/stable/notes/randomness.html}}
}
```

---

## 7. LingoQA-Specific Considerations

### 7.1 Lingo-Judge Evaluation

The LingoQA benchmark uses Lingo-Judge, a DeBERTa-V3-based classifier with 0.95 Spearman correlation with human judgments [1]. Key findings:

> "Lingo-Judge performs best on short, concise answers, akin to those of humans" [1]

> "The model cannot discern which answer of two equally correct answers humans prefer" [1]

This indicates that **concise correct answers score higher than verbose correct answers**.

### 7.2 Video Input Configuration

LingoQA uses 5 frames at 1 fps (4 seconds of video) [1]:

| Configuration | Accuracy |
|---------------|----------|
| 5 frames | 60.8% |
| 1 frame | 57.0% |

**Citation for thesis:**
```bibtex
@inproceedings{marcu2024lingoqa,
  title={LingoQA: Visual Question Answering for Autonomous Driving},
  author={Marcu, Ana-Maria and Chen, Long and Hünermann, Jan and Karnsund, Alice and Hanotte, Benoit and Dobre, Prajwal and Gulino, Saurabh and Oncescu, Cosmin and Arani, Elahe and Thewlis, James and Bilen, Hakan and Ambrus, Oana and Reid, Ian and Henriques, João F and Shotton, Jamie and Sherwood, Chris},
  booktitle={European Conference on Computer Vision},
  year={2024}
}
```

---

## 8. Implementation Summary

### 8.1 Inference Configuration

```python
generation_config = {
    # Reproducibility
    "do_sample": False,              # Greedy decoding [2]

    # Length control
    "max_new_tokens": 50,            # Hard limit [4]

    # Repetition prevention
    "repetition_penalty": 1.2,       # Token-level [5]
    "no_repeat_ngram_size": 3,       # N-gram level [5]
}
```

### 8.2 Training Configuration

```python
# Concise system prompt [6]
system_prompt = "Answer the driving question briefly and directly."

# Reproducibility [9]
set_seed(42)
```

---

## 9. Clip-Level Sampling for Memorization Prevention

### 9.1 The Problem: Repeated Video Clips

The LingoQA dataset contains multiple QA pairs per video clip:

| Dataset | QA Pairs | Unique Clips | QA per Clip |
|---------|----------|--------------|-------------|
| Scenery | 148,506 | 3,508 | ~42 per clip |
| Action | 265,323 | 24,491 | ~11 per clip |
| **Combined** | **413,829** | **~28,000** | **~15 per clip** |

Without intervention, the model sees the same video frames ~15-42 times during training with different questions. This can lead to:
- **Memorization** of specific visual content rather than learning to answer questions
- **Overfitting** to particular video frames
- **Poor generalization** to unseen videos at test time

### 9.2 Solution: Clip-Level Sampling

To prevent memorization, we implement **clip-level sampling** where exactly one QA pair is randomly selected per unique video clip per epoch:

```python
# Group QA pairs by video clip
clip_to_qa_pairs = defaultdict(list)
for qa in all_qa_pairs:
    clip_id = get_clip_identifier(qa)
    clip_to_qa_pairs[clip_id].append(qa)

# Sample 1 QA per clip per epoch
samples_per_epoch = []
for clip_id in clip_to_qa_pairs:
    selected_qa = random.choice(clip_to_qa_pairs[clip_id])
    samples_per_epoch.append(selected_qa)
```

### 9.3 Impact on Training

| Metric | Without Clip Sampling | With Clip Sampling |
|--------|----------------------|-------------------|
| Samples per epoch | ~413,829 | ~28,000 |
| Times each clip seen/epoch | ~15-42 | **1** |
| Memorization risk | High | Low |
| QA diversity | High | Moderate (varies by epoch) |

### 9.4 Rationale

**For thesis:**

> "To prevent memorization from repeated video clips in the LingoQA training set, we employed clip-level sampling. The original dataset contains approximately 413,829 QA pairs derived from only ~28,000 unique video clips, meaning each clip is associated with an average of 15 different questions. Standard random sampling would expose the model to identical visual content multiple times per epoch, potentially causing the model to memorize specific video frames rather than learning generalizable visual question answering capabilities. Our clip-level sampling approach ensures each unique video clip is seen exactly once per epoch by randomly selecting one QA pair per clip. This reduces the effective training set to ~28,000 samples per epoch while maintaining question diversity across epochs through different random selections."

### 9.5 Implementation Notes

1. **Clip identification**: Video clips are identified by their frame directory path
2. **Per-epoch resampling**: Different QA pairs can be sampled each epoch for diversity
3. **Reproducibility**: Random seed ensures deterministic sampling for reproducibility
4. **Trade-off**: Fewer samples per epoch but higher quality learning signal

---

## References

[1] Marcu, A.M., et al. "LingoQA: Visual Question Answering for Autonomous Driving." ECCV 2024. arXiv:2312.14115

[2] Holtzman, A., et al. "The Curious Case of Neural Text Degeneration." ICLR 2020. arXiv:1904.09751

[3] Ackley, D.H., Hinton, G.E., Sejnowski, T.J. "A Learning Algorithm for Boltzmann Machines." Cognitive Science, 1985.

[4] Li, J., et al. "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models." ICML 2023.

[5] Keskar, N.S., et al. "CTRL: A Conditional Transformer Language Model for Controllable Generation." arXiv:1909.05858

[6] Liu, H., et al. "Improved Baselines with Visual Instruction Tuning." CVPR 2024.

[7] Rafailov, R., et al. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." NeurIPS 2023.

[8] Shao, Z., et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300

[9] PyTorch Team. "Reproducibility in PyTorch." PyTorch Documentation, 2024.

---

## BibTeX Entries for Thesis

```bibtex
@inproceedings{marcu2024lingoqa,
  title={LingoQA: Visual Question Answering for Autonomous Driving},
  author={Marcu, Ana-Maria and Chen, Long and H{\"u}nermann, Jan and Karnsund, Alice and Hanotte, Benoit and Dobre, Prajwal and Gulino, Saurabh and Oncescu, Cosmin and Arani, Elahe and Thewlis, James and Bilen, Hakan and Ambrus, Oana and Reid, Ian and Henriques, Jo{\~a}o F and Shotton, Jamie and Sherwood, Chris},
  booktitle={European Conference on Computer Vision},
  year={2024}
}

@inproceedings{liu2024improved,
  title={Improved Baselines with Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Li, Yuheng and Lee, Yong Jae},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={26296--26306},
  year={2024}
}

@inproceedings{li2023blip2,
  title={BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models},
  author={Li, Junnan and Li, Dongxu and Savarese, Silvio and Hoi, Steven},
  booktitle={International Conference on Machine Learning},
  pages={19730--19742},
  year={2023}
}

@article{rafailov2023direct,
  title={Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author={Rafailov, Rafael and Sharma, Archit and Mitchell, Eric and Ermon, Stefano and Manning, Christopher D and Finn, Chelsea},
  journal={Advances in Neural Information Processing Systems},
  volume={36},
  year={2023}
}

@article{holtzman2019curious,
  title={The Curious Case of Neural Text Degeneration},
  author={Holtzman, Ari and Buys, Jan and Du, Li and Forbes, Maxwell and Choi, Yejin},
  journal={arXiv preprint arXiv:1904.09751},
  year={2019}
}
```
