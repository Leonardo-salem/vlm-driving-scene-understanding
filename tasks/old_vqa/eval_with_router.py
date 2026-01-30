#!/usr/bin/env python3
"""
Evaluate LingoQA using MoE (Mixture of Experts) routing.

Router automatically selects:
- Scenery adapter (checkpoint-400) for perception questions
- Action adapter for driving behavior questions

This achieves best performance by using specialized adapters.
"""

import argparse
import torch
import pandas as pd
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    DistilBertTokenizer,
    DistilBertForSequenceClassification
)
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from PIL import Image


class RouterClassifier:
    """Wrapper for router model to classify questions as Scenery vs Action."""

    def __init__(self, router_path, device='cuda'):
        self.device = device
        print(f"Loading router from {router_path}...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(router_path)
        self.model = DistilBertForSequenceClassification.from_pretrained(router_path)
        self.model.to(device)
        self.model.eval()
        print("✓ Router loaded")

    def classify(self, question):
        """
        Classify question as Scenery (0) or Action (1).
        Returns: (predicted_class, confidence)
        """
        inputs = self.tokenizer(
            question,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            pred = torch.argmax(outputs.logits, dim=-1).item()
            confidence = torch.softmax(outputs.logits, dim=-1)[0][pred].item()

        return pred, confidence


def load_adapter_model(base_model_id, adapter_path, device='cuda'):
    """Load Qwen2.5-VL with specific LoRA adapter."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    print(f"Loading base model: {base_model_id}")
    model = Qwen25VL.from_pretrained(
        base_model_id,
        device_map='auto',
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config
    )

    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model


def generate_answer(model, processor, image_path, question, max_tokens=64):
    """Generate answer for a single question."""
    # Load image
    image = Image.open(image_path).convert('RGB')

    # Create messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": question}
            ]
        }
    ]

    # Process
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        return_tensors="pt",
        padding=True
    ).to(model.device)

    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False
        )

    # Decode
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
    ap.add_argument('--eval_index', required=True, help='Evaluation CSV with questions')
    ap.add_argument('--base_model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--scenery_adapter',
                    default='/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-lingoqa/checkpoint-400')
    ap.add_argument('--action_adapter',
                    default='/data2/vlm-autonomous-mobility/outputs/models/qwen25vl-action-adapter/final')
    ap.add_argument('--router_path',
                    default='/home/ubuntu/router_model/best_model')
    ap.add_argument('--output_csv', required=True, help='Output predictions CSV')
    ap.add_argument('--max_tokens', type=int, default=64)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    print("=" * 80)
    print("MOE EVALUATION WITH ROUTING")
    print("=" * 80)
    print(f"Scenery adapter: {args.scenery_adapter}")
    print(f"Action adapter: {args.action_adapter}")
    print(f"Router: {args.router_path}")
    print("=" * 80)

    # Load router
    router = RouterClassifier(args.router_path, device=args.device)

    # Load evaluation data
    print(f"\nLoading evaluation data from {args.eval_index}...")
    eval_df = pd.read_csv(args.eval_index)
    print(f"✓ Loaded {len(eval_df)} samples")

    # Get unique questions
    unique_questions = eval_df[['question_id', 'question', 'segment_id', 'video_path']].drop_duplicates('question_id')
    print(f"✓ {len(unique_questions)} unique questions")

    # Load processor (shared by both models)
    processor = AutoProcessor.from_pretrained(args.base_model)

    # Initialize models as None (lazy loading)
    scenery_model = None
    action_model = None

    # Track routing statistics
    scenery_count = 0
    action_count = 0

    results = []

    print("\nStarting evaluation with MoE routing...")
    for _, row in tqdm(unique_questions.iterrows(), total=len(unique_questions)):
        question_id = row['question_id']
        question = row['question']
        segment_id = row['segment_id']
        image_path = row['video_path']

        # Route question
        pred_class, confidence = router.classify(question)

        if pred_class == 0:  # Scenery
            adapter_type = "scenery"
            scenery_count += 1

            # Lazy load Scenery model
            if scenery_model is None:
                print("\n[Loading Scenery adapter...]")
                scenery_model = load_adapter_model(
                    args.base_model,
                    args.scenery_adapter,
                    device=args.device
                )

            model = scenery_model

        else:  # Action
            adapter_type = "action"
            action_count += 1

            # Lazy load Action model
            if action_model is None:
                print("\n[Loading Action adapter...]")
                action_model = load_adapter_model(
                    args.base_model,
                    args.action_adapter,
                    device=args.device
                )

            model = action_model

        # Generate answer
        try:
            answer = generate_answer(
                model, processor, image_path, question,
                max_tokens=args.max_tokens
            )
        except Exception as e:
            print(f"\nError on question {question_id}: {e}")
            answer = "Error during generation"

        results.append({
            'question_id': question_id,
            'segment_id': segment_id,
            'prediction': answer,
            'router_class': adapter_type,
            'router_confidence': confidence
        })

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output_csv, index=False)

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"✓ Predictions saved to: {args.output_csv}")
    print(f"\nRouting statistics:")
    print(f"  - Scenery adapter: {scenery_count} questions ({scenery_count/len(unique_questions)*100:.1f}%)")
    print(f"  - Action adapter: {action_count} questions ({action_count/len(unique_questions)*100:.1f}%)")
    print(f"\nNext step: Score with LingoJudge")
    print(f"  python evaluate.py --predictions_path {args.output_csv} --batch_size 16")


if __name__ == '__main__':
    main()
