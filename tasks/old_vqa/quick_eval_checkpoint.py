#!/usr/bin/env python3
"""
Quick evaluation script to test a checkpoint on N samples.
Shows ground truth vs predicted answers.
"""
import argparse
import torch
import pandas as pd
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from PIL import Image


def generate_answer(model, processor, image_path, question, max_tokens=64):
    """Generate answer for a single question."""
    image = Image.open(image_path).convert('RGB')

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": question}
            ]
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        return_tensors="pt",
        padding=True
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False
        )

    output_text = processor.batch_decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    # Extract answer (after "assistant\n")
    if "assistant\n" in output_text:
        answer = output_text.split("assistant\n")[-1].strip()
    else:
        answer = output_text.strip()

    return answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True, help='Path to checkpoint to evaluate')
    ap.add_argument('--eval_index', default='/data/lingoqa/eval_index.csv')
    ap.add_argument('--base_model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--num_samples', type=int, default=50)
    ap.add_argument('--max_tokens', type=int, default=64)
    ap.add_argument('--output_file', default=None, help='Optional: save results to file')
    args = ap.parse_args()

    print("=" * 80)
    print(f"QUICK EVALUATION - {args.num_samples} samples")
    print("=" * 80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Eval data: {args.eval_index}")
    print("=" * 80)

    # Load eval data
    print(f"\nLoading evaluation data...")
    eval_df = pd.read_csv(args.eval_index)

    # Take first N samples
    eval_df = eval_df.head(args.num_samples)
    print(f"✓ Using {len(eval_df)} samples")

    # Load model
    print(f"\nLoading base model: {args.base_model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = Qwen25VL.from_pretrained(
        args.base_model,
        device_map='auto',
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config
    )

    print(f"Loading checkpoint: {args.checkpoint}")
    model = PeftModel.from_pretrained(model, args.checkpoint)
    model.eval()

    processor = AutoProcessor.from_pretrained(args.base_model)

    print(f"\n{'=' * 80}")
    print("Starting evaluation...")
    print(f"{'=' * 80}\n")

    results = []

    for idx, row in eval_df.iterrows():
        question_id = row['question_id']
        question = row['question']
        gt_answer = row['answer']
        image_path = row['video_path']  # eval uses video_path (but they're images)

        print(f"\n{'=' * 80}")
        print(f"Sample {idx + 1}/{len(eval_df)}")
        print(f"{'=' * 80}")
        print(f"Question ID: {question_id}")
        print(f"Image: {image_path}")
        print(f"\nQuestion:")
        print(f"  {question}")
        print(f"\nGround Truth:")
        print(f"  {gt_answer}")

        try:
            pred_answer = generate_answer(
                model, processor, image_path, question,
                max_tokens=args.max_tokens
            )

            print(f"\nPredicted:")
            print(f"  {pred_answer}")

            results.append({
                'question_id': question_id,
                'question': question,
                'ground_truth': gt_answer,
                'prediction': pred_answer,
                'image_path': image_path
            })

        except Exception as e:
            print(f"\n✗ Error generating answer: {e}")
            results.append({
                'question_id': question_id,
                'question': question,
                'ground_truth': gt_answer,
                'prediction': f"ERROR: {e}",
                'image_path': image_path
            })

    print(f"\n{'=' * 80}")
    print("EVALUATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"Evaluated {len(results)} samples")

    # Optionally save to file
    if args.output_file:
        results_df = pd.DataFrame(results)
        results_df.to_csv(args.output_file, index=False)
        print(f"\n✓ Results saved to: {args.output_file}")

    print("\nDone!")


if __name__ == '__main__':
    main()
