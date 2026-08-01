#!/usr/bin/env python3
"""
Evaluation script for Qwen2.5-VL-7B on LingoQA VQA task.
Uses 224x224 resolution to match LingoQA paper and training setup.

Updated to use 5 frames (video) to match LingoQA paper's experimental setup.
Paper: "5 frames over 4 seconds" achieves 60.8% vs 57.0% for single frame.

VERBOSITY CONTROL (based on research):
- Concise system prompt [Liu et al., CVPR 2024]
- Greedy decoding (do_sample=False) for reproducibility [Holtzman et al., 2019]
- Reduced max_new_tokens=50 [Li et al., BLIP-2, 2023]
- Repetition penalty to prevent loops [Keskar et al., 2019]

REPRODUCIBILITY:
- Fixed random seeds
- Deterministic CUDA operations

References:
- [Marcu et al., 2024] LingoQA: Visual Question Answering for Autonomous Driving. ECCV 2024.
- [Liu et al., 2024] Improved Baselines with Visual Instruction Tuning. CVPR 2024.
"""
from __future__ import annotations
import argparse, csv, torch, os, random
import numpy as np
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import PeftModel
from qwen_vl_utils import process_vision_info


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


# Concise system prompt - LingoQA's Lingo-Judge "performs best on short, concise answers"
# Reference: [Liu et al., CVPR 2024] - Response format prompts improve conciseness
SYSTEM = "Answer the driving question briefly and directly."
NUM_FRAMES = 5  # Match paper: 5 frames at 1Hz = 4 seconds of video

def truncate_answer(text: str, max_chars: int = 120) -> str:
    """Truncate to first sentence or max_chars"""
    t = text.strip()
    # Take first sentence if possible
    for sep in ['.', '!', '?']:
        if sep in t:
            t = t.split(sep)[0] + sep
            break
    return t[:max_chars].strip()

def get_video_frames(segment_dir: str, num_frames: int = NUM_FRAMES) -> list:
    """Get all frame paths for a segment directory.

    LingoQA paper uses 5 frames at 1Hz (4 seconds of video).
    Frames are named 0.jpg, 1.jpg, 2.jpg, 3.jpg, 4.jpg
    """
    frames = []
    for i in range(num_frames):
        frame_path = os.path.join(segment_dir, f"{i}.jpg")
        if os.path.exists(frame_path):
            frames.append(frame_path)
    return frames


@torch.inference_mode()
def answer(model, processor, segment_dir: str, question: str, max_new_tokens=64) -> str:
    """Generate answer using 5-frame video input (matching LingoQA paper setup).

    Args:
        segment_dir: Directory containing frames 0.jpg-4.jpg
        question: The question to answer
    """
    # Get all 5 frames for the video
    frame_paths = get_video_frames(segment_dir)

    if not frame_paths:
        return "Error: No frames found"

    # Use video format with list of frame paths (Qwen2.5-VL video input)
    # This matches the training setup which uses 5 frames
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "video", "video": frame_paths, "fps": 1.0},  # 5 frames at 1Hz = 4 seconds
            {"type": "text", "text": question}
        ]}
    ]

    # Apply chat template WITH generation prompt - this adds the "assistant" tag
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Process vision info
    images, videos = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        return_tensors='pt'
    ).to(model.device)

    # Generate with settings optimized for concise, reproducible answers
    # Reference: [Li et al., BLIP-2, 2023] - max_tokens=10 for VQA benchmarks
    # Reference: [Holtzman et al., 2019] - Greedy decoding for reproducibility
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,              # Greedy decoding for reproducibility
        temperature=1.0,              # No effect with do_sample=False, but explicit
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        no_repeat_ngram_size=3,       # Prevent 3-gram repetition
        repetition_penalty=1.2,       # Slightly increased to reduce verbosity
    )

    # Decode only the new tokens
    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    generated = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Clean up the output
    generated = generated.strip()

    # Try to extract content after "assistant"
    if generated.lower() == "assistant" or generated.lower().startswith("assistant"):
        parts = generated.split('\n')
        for part in parts[1:]:
            if part.strip():
                return part.strip()
        return "Unable to generate answer"

    return generated if generated else "No answer generated"

def main():
    ap = argparse.ArgumentParser(description="Evaluate Qwen2.5-VL-7B on LingoQA")
    ap.add_argument('--eval_index', default='/data/lingoqa/eval_index.csv')
    ap.add_argument('--model_id', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--adapter', default=None, help='Path to LoRA adapter')
    ap.add_argument('--pred_csv', default=None, help='Output predictions CSV')
    ap.add_argument('--debug', action='store_true', help='Print debug info for first 5 samples')
    ap.add_argument('--max_tokens', type=int, default=50, help='Max new tokens (reduced for conciseness)')
    ap.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    args = ap.parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)
    print(f"Random seed: {args.seed} (for reproducibility)")

    # Set default output path based on adapter
    if args.pred_csv is None:
        if args.adapter:
            adapter_dir = os.path.dirname(args.adapter)
            args.pred_csv = os.path.join(adapter_dir, 'predictions_7b.csv')
        else:
            args.pred_csv = 'predictions_7b.csv'

    # Load model
    print(f"Loading base model: {args.model_id}")
    model = Qwen25VL.from_pretrained(
        args.model_id,
        device_map='auto',
        torch_dtype=torch.bfloat16
    )

    if args.adapter:
        print(f"Loading LoRA adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)

    model.eval()

    # Load processor with 224x224 resolution (matches LingoQA paper and training)
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=224 * 224,  # 224px (match paper)
        max_pixels=224 * 224,  # 224px exactly
    )
    print(f"Resolution: 224x224 (matches LingoQA paper)")
    print(f"System prompt: \"{SYSTEM}\"")
    print(f"Max tokens: {args.max_tokens} (reduced for conciseness)")
    print(f"Decoding: Greedy (do_sample=False) for reproducibility")

    # Load evaluation data
    rows = list(csv.DictReader(open(args.eval_index)))
    print(f"Starting evaluation on {len(rows)} samples...")

    predictions = []
    for i, r in enumerate(rows):
        if i % 100 == 0:
            print(f"Progress: {i}/{len(rows)} samples processed...")

        try:
            # Get segment directory from video_path (which points to 0.jpg)
            # e.g., /data/lingoqa/evaluation/images/val/segment_id/0.jpg -> /data/lingoqa/evaluation/images/val/segment_id/
            video_path = r['video_path']
            segment_dir = os.path.dirname(video_path)

            # Generate answer using all 5 frames
            ans = answer(model, processor, segment_dir, r['question'], args.max_tokens)
            ans = truncate_answer(ans, max_chars=120)  # Truncate to improve scoring

            if args.debug and i < 5:
                print(f"\nSample {i}:")
                print(f"  Question: {r['question']}")
                print(f"  Generated: '{ans}'")
                print(f"  [DEBUG] raw length: {len(ans)} chars")
                frames = get_video_frames(segment_dir)
                print(f"  Segment dir: {segment_dir}")
                print(f"  Frames found: {len(frames)}")

            predictions.append({
                'question_id': r['question_id'],
                'segment_id': r['segment_id'],
                'answer': ans
            })

        except Exception as e:
            print(f"Error on sample {i}: {e}")
            predictions.append({
                'question_id': r['question_id'],
                'segment_id': r['segment_id'],
                'answer': f"Error: {e}"
            })

    print(f"Evaluation completed! Processed {len(predictions)} samples.")

    # Save predictions
    with open(args.pred_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['question_id', 'segment_id', 'answer'])
        w.writeheader()
        w.writerows(predictions)

    print(f'Predictions saved to: {args.pred_csv}')

    # Show sample predictions
    print("\nSample predictions:")
    for pred in predictions[:3]:
        print(f"  {pred['question_id'][:8]}...: {pred['answer'][:50]}...")

    print("\n" + "="*60)
    print("To calculate scores, run:")
    print(f"  cd /home/ubuntu/vlm-autonomous-mobility/tasks/vqa")
    print(f"  python evaluate.py --predictions_path {args.pred_csv}")
    print("="*60)

if __name__ == '__main__':
    main()
