# Trajectory + Reasoning Task: Research & Planning

**Last updated**: 2026-02-08
**Status**: Research phase — no code written yet

---

## 1. CoVLA Dataset Overview

**Paper**: "CoVLA: Comprehensive Vision-Language-Action Dataset for Autonomous Driving"
**Authors**: Hidehisa Arai, Keita Miwa, Kento Sasaki, Yu Yamaguchi, Kohei Watanabe, Shunsuke Aoki, Issei Yamamoto (Turing Inc.)
**Published**: WACV 2025 (Oral), arXiv:2408.10845

### Dataset Scale

| Version | Scenes | Duration | Train | Val | Test |
|---------|--------|----------|-------|-----|------|
| Full | 10,000 clips | 80+ hours | 302,989 | 64,153 | 64,920 |
| Mini (what we have) | 50 clips | ~25 min | 24,000 | 6,000 | — |

### Per-Frame Annotations

- **Image**: Front camera, 1928x1208 px, 20 FPS
- **Caption**: Auto-generated scene description (rule-based + VideoLLaMA 2)
- **Trajectory**: 60 waypoints at 20Hz over 3 seconds, ego-relative [x, y, z]
- **Vehicle state**: speed (vEgo), acceleration (aEgo), steering angle, brake, gas, blinkers, gear, IMU, GNSS
- **Camera calibration**: Intrinsic + extrinsic matrices

### Caption Generation Pipeline

Two-phase automated process:
1. **Rule-based**: Generated from CAN/sensor data (speed, acceleration, trajectory curvature, leading vehicle, traffic lights)
2. **VLM enhancement**: VideoLLaMA 2 processes 8 representative frames from 60-frame windows, with rule-based captions as factual constraints to reduce hallucination. Adds weather, road type, pedestrian presence, risk assessment.

### Trajectory Format

- **Raw**: 60 x [x, y, z] coordinates, 20Hz, 3-second horizon
- **Coordinate system**: Ego-relative (index 0 ≈ [0, 0, 0] = current position)
- **x** = longitudinal (forward), **y** = lateral, **z** = vertical (near-zero)
- **Quality filtering**: Kalman filter on GNSS+IMU, distance threshold 1.59m between points, vibration detection, invalid rate reduced to 2.6%

### Our Subsampling (from `convert_covla.py`)

60 points → 6 waypoints at 0.5s intervals:
- Indices: 10, 20, 30, 40, 50, 59 → t=0.5s, 1.0s, 1.5s, 2.0s, 2.5s, 3.0s
- Only (x, y) kept (z dropped), rounded to 2 decimal places
- Output as plain text in assistant response

---

## 2. Who Has Used CoVLA

### 2.1 CoVLA-Agent (Original Paper, WACV 2025)

The original paper proposes CoVLA-Agent as a baseline model.

**Architecture**:
- Vision encoder: **CLIP ViT-L/14** (224x224, frozen)
- Language model: **Llama-2 7B**
- Additional input: ego vehicle speed embedded via MLP
- Dual-head output: cross-entropy loss (captions) + MSE loss (trajectories), weighted equally
- Special trajectory query tokens as input, MLP head produces 10 x (x,y,z) = 30 values
- Training format: LLaVA instruction tuning

**Key Results**:

| Condition | ADE (m) | FDE (m) |
|-----------|---------|---------|
| With GT captions | **0.814** | **1.655** |
| With predicted captions | 0.955 | 2.239 |

**Key findings**:
- Using ground truth captions improves ADE by 14.8% and FDE by 26.1%
- Caption quality directly affects trajectory quality — words like "deceleration", "left", "curve", "turning" are most impactful
- This validates that language grounding improves trajectory prediction

**Important**: CoVLA-Agent uses an **MLP regression head** for trajectories, NOT text generation. The language model generates captions via cross-entropy, but trajectories come from a separate MLP head using MSE loss. This is different from our approach of generating trajectories as text tokens.

### 2.2 Poutine (2025) — 1st Place Waymo E2E Driving Challenge

**Paper**: "Poutine: Vision-Language-Trajectory Pre-Training and Reinforcement Learning Post-Training Enable Robust End-to-End Autonomous Driving" (arXiv:2506.11234)

**This is the most relevant work for us** — uses the same base model (Qwen2.5-VL-3B).

**Architecture**:
- Base model: **Qwen2.5-VL-3B-Instruct** (vision encoder frozen, language modules trained)
- Input: Camera images
- Output: Trajectories as **natural language text** (no custom tokenizer, no MLP head)

**Training approach**:
1. **Pre-training on CoVLA**: Used ~10% of CoVLA frames (uniformly subsampled from 83 hours)
2. **Fine-tuning on WOD-E2E**: 11 hours of Waymo Open Dataset long-tail data
3. **RL post-training**: Reinforcement learning with closed-loop simulation for safety

**Trajectory format adaptation**:
- Stored future **5-second** trajectory at **4 Hz** (to match WOD-E2E format, different from CoVLA's 3s/20Hz)
- Predicted at **1-second intervals** (5 waypoints)
- Upsampled via **cubic spline interpolation** for smooth paths
- Encoded as **plain natural language text** — no special tokenizer or discrete bins

**Results**:
- **RFS (Realism Feasibility Score) = 7.99** on WOD-E2E test → **1st place** by a large margin
- Variant trained ONLY on CoVLA (Japanese driving) achieved RFS=7.74 on US Waymo data **zero-shot**
- This proves CoVLA pre-training transfers cross-domain (Japan → US, left-hand → right-hand driving)

**Key takeaway for us**: Poutine shows that Qwen2.5-VL-3B + plain text trajectory representation + standard language modeling loss works well. No need for discrete bins, MLP heads, or custom tokenizers.

### 2.3 MCAM (ICCV 2025) — Captioning Focus

**Paper**: "MCAM: Multimodal Causal Analysis Model for Ego-Vehicle-Level Driving Video Understanding" (arXiv:2507.06072)

- Uses CoVLA as a **primary evaluation benchmark** (alongside BDD-X)
- Split: 42,000 train / 6,000 val / 12,000 test clips
- Focus: **captioning** (CIDEr 275.4, BLEU-4 75.3, METEOR 50.2, ROUGE 80.7)
- Not directly relevant to trajectory prediction, but shows CoVLA is used for driving scene understanding
- GitHub: https://github.com/SixCorePeach/MCAM

### 2.4 Other Papers Using CoVLA Data

- **dVLM-AD** (Dec 2025, arXiv:2512.04459): Uses CoVLA as one of 5 datasets for alignment training (~145K driving QA pairs)
- **Drive-JEPA** (Jan 2026, arXiv:2601.22032): Uses CoVLA videos for V-JEPA encoder pre-training (208h total across 3 datasets). SOTA on NAVSIM (93.3 PDMS)
- **AutoTrust** (TMLR 2025, arXiv:2412.15206): Uses CoVLA-mini as evaluation dataset for trustworthiness benchmarking of driving VLMs

### 2.5 Papers that Only Cite CoVLA (Not Use It)

- **VLA-MP** (Sensors 2025): Cites in related work for physics-constrained driving
- **VLA Survey** (ICCV 2025 Workshop): Lists as key VLA dataset alongside nuScenes and Waymo
- **DriveRX** (2025): Does NOT use CoVLA despite using Qwen2.5-VL-3B — uses DriveLM/nuScenes instead
- **AlayaNeW/QA_from_CoVLA_zh**: Chinese adaptation of CoVLA QA pairs for LLaMA-Factory fine-tuning (3.2K downloads on HuggingFace)
- 54 total citations on Semantic Scholar as of Feb 2026

**Key takeaway**: No formal leaderboard exists. Only CoVLA-Agent and Poutine do trajectory prediction on CoVLA. Our results would be among the first systematic multi-model comparisons.

---

## 3. How VLMs Represent Trajectories

### 3.1 Plain Text Numbers (Recommended for us)

Output coordinates as floating-point strings. Example: `"[(1.23, 4.56), (2.34, 5.67)]"`

**Used by**: GPT-Driver, EMMA (Waymo), DriveVLM, LLaViDA, **Poutine**

- Precision: ~2 decimal places (centimeter-level)
- Tokenization: BPE splits `23.17` into `["23", ".", "17"]` (5-10 tokens per waypoint pair)
- Loss: Standard cross-entropy language modeling loss
- Pros: Simple, no vocab changes, works with any VLM
- Cons: BPE wasn't designed for numbers; multi-token per coordinate

**This is what Poutine used with Qwen2.5-VL-3B, achieving 1st place on Waymo.**

### 3.2 Discrete Bin Quantization

Quantize coordinates into N bins, represent as special tokens (e.g., `<bin_256>`).

**Used by**: DriveLM-Agent (512 bins), DriveRX (512 bins)

- With 512 bins over 100m range → ~0.2m resolution
- 1 token per coordinate value
- Requires adding special tokens to tokenizer
- More precise but adds complexity

### 3.3 VQ-VAE / Codebook

Encode trajectory via VQ-VAE, quantize to codebook indices.

**Used by**: LatentVLA (16 tokens), AutoVLA (2048 tokens via K-means)

- Compressed: entire trajectory in few tokens
- Requires separate encoder/decoder training

### 3.4 MLP Decision Heads

Replace text generation head with MLP for numerical outputs.

**Used by**: CoVLA-Agent (original), DriveGPT4-V2

- No parsing needed, exact numerical output
- Requires architecture modification — not compatible with standard VLM inference

### Recommendation

**Use plain text numbers** — same as Poutine (which used Qwen2.5-VL-3B like us). Simplest approach, proven to work, no architecture changes needed.

---

## 4. Evaluation Metrics

### 4.1 ADE (Average Displacement Error)

```
ADE = (1/T) × Σ_t ||p̂_t - p_t||₂
```

Mean L2 distance across all T predicted waypoints. Lower is better.

### 4.2 FDE (Final Displacement Error)

```
FDE = ||p̂_T - p_T||₂
```

L2 distance at the last predicted point only.

### 4.3 Other Metrics (optional)

- **L2 at horizons**: ADE at 1s, 2s, 3s separately (common on nuScenes)
- **Collision Rate (CR)**: % of predicted trajectories colliding with other objects
- **Reasoning quality**: LLM-as-Judge or GPT-4 scoring on scene analysis text

### Reference Values

| Method | Dataset | ADE (m) | FDE (m) | Notes |
|--------|---------|---------|---------|-------|
| CoVLA-Agent (GT captions) | CoVLA | 0.814 | 1.655 | MLP head, CLIP+Llama-2 7B |
| CoVLA-Agent (pred captions) | CoVLA | 0.955 | 2.239 | Same model, predicted captions |
| GPT-Driver | nuScenes | — | — | L2: 0.27(1s), 0.74(2s), 1.52(3s) |
| Poutine (CoVLA pretrain) | WOD-E2E | — | — | RFS=7.99 (1st place) |
| Constant velocity baseline | — | ~1.0-1.5 | ~2.0-3.0 | Simple extrapolation |

### Parsing Trajectory from Model Output

Need regex to extract (x, y) pairs from text:
```python
import re
coordinates = re.findall(r"\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)", model_output)
```

Handle failures: if parsing fails, skip sample or use fallback (straight-ahead trajectory based on current speed).

---

## 5. Key Papers for Reference

| Paper | Year/Venue | Model | Trajectory Repr. | Key Insight |
|-------|------------|-------|-------------------|-------------|
| CoVLA | WACV 2025 | CLIP+Llama-2 7B | MLP head (MSE) | Language grounding improves trajectory |
| Poutine | 2025 (Waymo Challenge) | **Qwen2.5-VL-3B** | **Plain text** | CoVLA pre-training + RL post-training = 1st place |
| GPT-Driver | NeurIPS 2023 WS | GPT-3.5 | Plain text | Trajectory as language tokens works |
| EMMA | 2024 (Waymo) | Gemini | Plain text | Co-training improves all tasks |
| DriveVLM | 2024 | Qwen-VL 9.6B | Plain text | Hierarchical chain-of-thought |
| LLaViDA | 2024 | VLM | Plain text + TPO | Trajectory Preference Optimization |
| DriveLM | ECCV 2024 | VLM | 512 discrete bins | Graph VQA for driving |
| DriveRX | 2025 | Qwen2.5-VL-3B | 512 discrete bins | Cross-task reasoning |

---

## 6. Issues in Our Current Data Pipeline

### 6.1 Data Leakage (CRITICAL)

Current `convert_covla.py` splits at **frame level** — adjacent frames from the same driving clip can appear in both train and val. This inflates validation metrics.

**Fix**: Split at **scene/clip level** (50 scenes → 40 train / 10 val).

### 6.2 Last Waypoint Mismatch (MINOR)

Label says t=3.0s but actual index is 59 (= 2.95s). Off by 50ms.

### 6.3 No Coordinate Normalization (CONSIDER)

Raw meter values can range 0.1 to 50+. Some papers normalize to [-1, 1] or use fixed ranges. However, Poutine used raw coordinates as text successfully.

### 6.4 Single Image vs Multi-Frame

CoVLA data has sequential frames at 20Hz. We currently use single frames. Multi-frame (video) input could help trajectory prediction since motion information is implicit in temporal sequences. However:
- Poutine used single images
- CoVLA-Agent used single images
- Our VQA script handles video — could adapt if needed

---

## 7. Proposed Approach

Based on the research, here's the recommended approach:

### Framework
**Custom HF Trainer + PEFT** (same as VQA) for consistency and eval control.

### Trajectory Representation
**Plain text numbers** with 2 decimal places (same as Poutine/EMMA/GPT-Driver).

### Training
- Same QLoRA config as VQA (r=16, alpha=32, lr=2e-5, etc.)
- Single image input (like Poutine and CoVLA-Agent)
- Standard language modeling loss on the full response (scene analysis + trajectory)
- Data: 24K train / 6K val from CoVLA Mini (after fixing scene-level split)

### Evaluation
- Parse (x, y) coordinates from model output via regex
- Compute ADE and FDE against ground truth waypoints
- Optionally evaluate reasoning quality (LLM judge or BLEU/ROUGE)
- Compare against CoVLA-Agent baseline (ADE=0.814, FDE=1.655 with GT captions)

### Data Format (existing, keep as-is)

The existing `convert_covla.py` produces ShareGPT-format JSON with a system prompt,
user message (image + question + vehicle state), and assistant response (reasoning + trajectory).

**User message includes**:
- `[REASONING_TRAJECTORY]` task tag
- Scene analysis instruction
- Current vehicle state (speed, acceleration, steering angle)

**Assistant response includes**:
- Scene description and risk assessment text
- Predicted trajectory as 6 waypoints: `[(x1, y1), (x2, y2), ..., (x6, y6)]`
- Waypoints at 0.5s intervals over 3 seconds

**Example assistant output format**:
```
The ego vehicle is traveling at moderate speed on a straight road with light traffic.
A vehicle ahead is maintaining distance. No immediate risks detected.

Predicted trajectory (next 3 seconds):
[(6.55, 0.02), (13.1, 0.04), (19.65, 0.06), (26.2, 0.08), (32.75, 0.1), (39.3, 0.12)]
```

---

## 8. Next Steps

1. **Fix data leakage**: Rewrite `convert_covla.py` to split at scene level (40 train / 10 val)
2. **Adapt VQA training script**: Modify `train_vqa.py` for single-image input + trajectory data format
3. **Write trajectory evaluation script**: Parse trajectories from model output, compute ADE/FDE
4. **Train and evaluate**: Run with same QLoRA config as VQA, compare against CoVLA-Agent baselines
5. **Iterate**: Based on results, consider adding coordinate normalization, multi-frame input, or other improvements