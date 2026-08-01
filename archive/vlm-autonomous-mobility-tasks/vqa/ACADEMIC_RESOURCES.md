# Academic Resources for Master Thesis

**Last Updated:** 2026-01-21
**Purpose:** Curated academic references for thesis writing on VLM fine-tuning for autonomous driving

---

## Table of Contents
1. [LoRA & Parameter-Efficient Fine-Tuning](#1-lora--parameter-efficient-fine-tuning)
2. [Vision-Language Model Fine-Tuning](#2-vision-language-model-fine-tuning)
3. [Overfitting & Regularization Techniques](#3-overfitting--regularization-techniques)
4. [Data Repetition & Scaling](#4-data-repetition--scaling)
5. [LingoQA Benchmark](#5-lingoqa-benchmark)
6. [How to Use These in Your Thesis](#how-to-use-these-in-your-thesis)

---

## 1. LoRA & Parameter-Efficient Fine-Tuning

### 1.1 Foundational Paper
**LoRA: Low-Rank Adaptation of Large Language Models**
- Authors: Hu, E., Shen, Y., Wallis, P., et al.
- Published: 2021 (ICLR 2022)
- ArXiv: https://arxiv.org/abs/2106.09685
- Citation: 5000+ citations
- Key contribution: Introduces low-rank matrices for efficient fine-tuning

**Cite as:**
```bibtex
@article{hu2021lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  journal={arXiv preprint arXiv:2106.09685},
  year={2021}
}
```

### 1.2 LoRA Dropout for Overfitting Control
**LoRA Dropout as a Sparsity Regularizer for Overfitting Control**
- Authors: Lin, Y., et al.
- Published: April 2024
- ArXiv: https://arxiv.org/abs/2404.09610
- Key contribution: Theoretical analysis showing dropout in LoRA provides generalization bounds

**Relevance to your thesis:** Explains WHY LoRA dropout prevents overfitting (sparsity regularization)

**Cite as:**
```bibtex
@article{lin2024lora,
  title={LoRA Dropout as a Sparsity Regularizer for Overfitting Control},
  author={Lin, Yang and others},
  journal={arXiv preprint arXiv:2404.09610},
  year={2024}
}
```

### 1.3 LoRA Survey
**A Survey on LoRA of Large Language Models**
- Published: 2024, Frontiers of Computer Science
- URL: https://link.springer.com/article/10.1007/s11704-024-40663-9
- Key contribution: Comprehensive survey of LoRA variants and applications

### 1.4 LoRA vs Full Fine-tuning
**Beyond Full Fine-tuning: Harnessing the Power of LoRA**
- Published: ACL/LREC 2024
- URL: https://aclanthology.org/2024.lrec-main.206.pdf
- Key finding: "LoRA with >20% learnable parameters remains robust against overfitting"

---

## 2. Vision-Language Model Fine-Tuning

### 2.1 What Matters in VLM Training
**What matters when building vision-language models?**
- Authors: Laurencon, H., et al.
- Published: NeurIPS 2024
- ArXiv: https://arxiv.org/abs/2405.02246
- URL: https://proceedings.neurips.cc/paper_files/paper/2024/file/a03037317560b8c5f2fb4b6466d4c439-Paper-Conference.pdf
- Key insights: Multi-stage training, data repetition effects, training mixture impact

**Relevance to your thesis:** Discusses data repetition and its effects on VLM training

**Cite as:**
```bibtex
@inproceedings{laurencon2024matters,
  title={What matters when building vision-language models?},
  author={Lauren{\c{c}}on, Hugo and others},
  booktitle={Advances in Neural Information Processing Systems},
  year={2024}
}
```

### 2.2 VLM Survey
**A comprehensive survey of Vision-Language Models**
- Published: Information Fusion, 2025
- URL: https://www.sciencedirect.com/science/article/abs/pii/S1566253525006955
- Coverage: Pretrained models, fine-tuning, prompt engineering, adapters, benchmarks

### 2.3 Efficient VLM Fine-Tuning Survey
**A survey of efficient fine-tuning methods for Vision-Language Models**
- Published: Computers & Graphics, 2024
- URL: https://www.sciencedirect.com/science/article/abs/pii/S0097849324000128
- Focus: Prompt and Adapter methods

### 2.4 Driving-Specific VLM
**CityLLaVA: Efficient Fine-Tuning for VLMs in City Scenario**
- Published: CVPR 2024 Workshop (AI City)
- URL: https://openaccess.thecvf.com/content/CVPR2024W/AICity/papers/Duan_CityLLaVA_Efficient_Fine-Tuning_for_VLMs_in_City_Scenario_CVPRW_2024_paper.pdf
- Relevance: Autonomous driving VLM fine-tuning

---

## 3. Overfitting & Regularization Techniques

### 3.1 NEFTune (Noisy Embeddings)
**NEFTune: Noisy Embeddings Improve Instruction Finetuning**
- Authors: Jain, N., et al. (University of Maryland)
- Published: ICLR 2024
- ArXiv: https://arxiv.org/abs/2310.05914
- GitHub: https://github.com/neelsjain/NEFTune
- Key result: LLaMA-2-7B improved from 29.79% to 64.69% on AlpacaEval

**How it works:**
```python
noise = uniform(-1, 1) * (alpha / sqrt(L * d))
embeddings = embeddings + noise
```

**Cite as:**
```bibtex
@inproceedings{jain2024neftune,
  title={NEFTune: Noisy Embeddings Improve Instruction Finetuning},
  author={Jain, Neel and others},
  booktitle={International Conference on Learning Representations},
  year={2024}
}
```

### 3.2 Weight Decay (L2 Regularization)
**Deep Learning** (Textbook)
- Authors: Goodfellow, I., Bengio, Y., Courville, A.
- Published: 2016, MIT Press
- URL: https://www.deeplearningbook.org/
- Chapter 7: Regularization for Deep Learning

---

## 4. Data Repetition & Scaling

### 4.1 Data-Constrained Training
**Scaling Data-Constrained Language Models**
- Published: 2023
- ArXiv: https://arxiv.org/abs/2305.16264
- Key finding: "Repeated tokens provide less useful information than new ones"
- Relevance: Theoretical basis for why data repetition causes overfitting

**Cite as:**
```bibtex
@article{muennighoff2023scaling,
  title={Scaling Data-Constrained Language Models},
  author={Muennighoff, Niklas and others},
  journal={arXiv preprint arXiv:2305.16264},
  year={2023}
}
```

### 4.2 Sample Weighting
**Learning to Reweight Examples for Robust Deep Learning**
- Published: ICML 2018
- URL: https://proceedings.mlr.press/v80/ren18a/ren18a.pdf
- Key contribution: Meta-learning approach to automatically weight samples

### 4.3 Optimal Sample Weights
**LOW: Training Deep Neural Networks by Learning Optimal Sample Weights**
- Published: Pattern Recognition, 2021
- URL: https://www.sciencedirect.com/science/article/abs/pii/S0031320320303885
- Key contribution: Quadratic optimization for sample weight selection

---

## 5. LingoQA Benchmark

### 5.1 LingoQA Paper
**LingoQA: Video Question Answering for Autonomous Driving**
- This is your primary benchmark
- Check the original paper for proper citation
- Key metrics: 5-frame evaluation, LingoJudge scoring
- Paper baseline: 60.8% (5-frame model)

---

## How to Use These in Your Thesis

### In Literature Review Section:
1. **LoRA Background:** Cite [Hu et al., 2021] for LoRA fundamentals
2. **Overfitting in LoRA:** Cite [Lin et al., 2024] for theoretical analysis
3. **VLM Training:** Cite [Laurencon et al., 2024] for training insights
4. **Data Repetition:** Cite [Muennighoff et al., 2023] for scaling laws

### In Methodology Section:
1. Describe anti-overfitting measures with citations
2. Reference NEFTune if implemented
3. Explain combined dataset approach

### In Results Section:
1. Compare with LingoQA paper baseline (60.8%)
2. Show checkpoint evaluation results
3. Discuss overfitting indicators (loss vs benchmark divergence)

---

## Quick Reference: Anti-Overfitting Measures Used

| Measure | Citation | Status |
|---------|----------|--------|
| Lower LR (2e-5) | Standard practice | Implemented |
| Weight Decay (0.01) | [Goodfellow et al., 2016] | Implemented |
| LoRA Dropout (0.1) | [Lin et al., 2024] | Implemented |
| Combined Dataset | [Muennighoff et al., 2023] | Implemented |
| Cosine LR Scheduler | Standard practice | Implemented |
| NEFTune | [Jain et al., 2024] | Pending evaluation |

---

## Notes

- All URLs verified as of January 2026
- Prefer peer-reviewed versions when available
- Check Google Scholar for latest citation counts
- ArXiv papers may have updated versions - check for latest
