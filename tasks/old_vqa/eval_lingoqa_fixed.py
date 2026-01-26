#!/usr/bin/env python3
"""Fixed evaluation script for LingoQA that matches training format exactly"""
from __future__ import annotations
import argparse, csv, torch, os
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VL
from peft import PeftModel
from qwen_vl_utils import process_vision_info

SYSTEM = "Answer concisely."

def truncate_answer(text: str, max_chars: int = 120) -> str:
    """Truncate to first sentence or max_chars"""
    t = text.strip()
    # Take first sentence if possible
    for sep in ['.', '!', '?']:
        if sep in t:
            t = t.split(sep)[0] + sep
            break
    return t[:max_chars].strip()

@torch.inference_mode()
def answer(model, processor, image_path: str, question: str, max_new_tokens=64) -> str:
    """Generate answer matching the exact training format"""
    
    # Match training format exactly - messages with system, user, and assistant structure
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "image", "image": image_path},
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
    
    # Generate - the model should continue after the assistant tag
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        no_repeat_ngram_size=3,
        repetition_penalty=1.1,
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval_index', required=True)  # CSV with evaluation samples
    ap.add_argument('--model_id', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--adapter', default=None)  # Path to LoRA adapter
    ap.add_argument('--pred_csv', default='predictions.csv')
    ap.add_argument('--debug', action='store_true', help='Print debug info for first 5 samples')
    ap.add_argument('--max_tokens', type=int, default=64, help='Max new tokens')
    args = ap.parse_args()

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
    processor = AutoProcessor.from_pretrained(args.model_id)
    
    # Load evaluation data
    rows = list(csv.DictReader(open(args.eval_index)))
    print(f"Starting evaluation on {len(rows)} samples...")
    
    predictions = []
    for i, r in enumerate(rows):
        if i % 100 == 0:
            print(f"Progress: {i}/{len(rows)} samples processed...")
        
        try:
            # Generate answer
            ans = answer(model, processor, r['video_path'], r['question'], args.max_tokens)
            ans = truncate_answer(ans, max_chars=120)  # Truncate to improve scoring
            
            if args.debug and i < 5:
                print(f"\nSample {i}:")
                print(f"  Question: {r['question']}")
                print(f"  Generated: '{ans}'")
                print(f"  [DEBUG] raw length: {len(ans)} chars")
                video_path = r.get('video_path', '')
                if video_path and os.path.exists(video_path):
                    print(f"  Image found: {video_path}")
                else:
                    print(f"  Image missing: {video_path}")
            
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

if __name__ == '__main__':
    main()