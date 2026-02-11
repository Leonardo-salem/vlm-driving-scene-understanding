"""
Run zero-shot VQA baseline: base Qwen2.5-VL-3B (no fine-tuning) on LingoQA test set.
Then score with Lingo-Judge.
"""
import subprocess
import sys
import os
import json
import time

PROJECT = '.'
CONFIG = 'configs/inference/qwen2.5-3b_vqa_zeroshot.yaml'
PRED_DIR = 'results/predictions/vqa_zeroshot_baseline'
TEST_FILE = 'data/processed/vqa_test.json'
REFS_FILE = 'data/processed/vqa_test_refs.json'

os.chdir(PROJECT)

# Step 1: Run inference
print("=" * 60)
print("STEP 1: Running zero-shot inference on 500 LingoQA test questions")
print("Model: Qwen2.5-VL-3B-Instruct (NO fine-tuning)")
print("=" * 60)

t0 = time.time()
result = subprocess.run(
    ['llamafactory-cli', 'train', CONFIG],
    cwd=PROJECT
)
t_infer = time.time() - t0

if result.returncode != 0:
    print(f"ERROR: Inference failed with code {result.returncode}")
    sys.exit(1)

pred_file = os.path.join(PRED_DIR, 'generated_predictions.jsonl')
if not os.path.exists(pred_file):
    print(f"ERROR: No predictions at {pred_file}")
    sys.exit(1)

# Load predictions
predictions = []
with open(pred_file) as f:
    for line in f:
        predictions.append(json.loads(line.strip()))
print(f"\nGenerated {len(predictions)} predictions in {t_infer/60:.1f} min")

# Step 2: Score with Lingo-Judge
print("\n" + "=" * 60)
print("STEP 2: Scoring with Lingo-Judge")
print("=" * 60)

# Load test data and refs
test_data = json.load(open(TEST_FILE))
refs_data = json.load(open(REFS_FILE))

# Build refs lookup: question_id -> [ref1, ref2, ...]
refs_by_qid = {}
for ref in refs_data:
    refs_by_qid[ref['question_id']] = ref['references']

# Import Lingo-Judge
sys.path.insert(0, os.path.join(PROJECT, 'evaluation'))
from eval_vqa import LingoJudge

judge = LingoJudge()
print("Lingo-Judge model loaded")

# Score each prediction
correct = 0
total = 0
results_detail = []

for sample, pred_obj in zip(test_data, predictions):
    qid = sample['question_id']
    question = sample['conversations'][0]['value']
    # Remove image tags and [VQA] prefix for display
    question_clean = question.replace('<image>', '').replace('\n[VQA] ', '').strip()

    pred_text = pred_obj.get('predict', '')
    refs = refs_by_qid.get(qid, [])

    if not refs:
        print(f"WARNING: No refs for question {qid}")
        continue

    # Score: pass all references at once (score_single handles max internally)
    result = judge.score_single(question_clean, refs, pred_text)
    max_logit = result['score']
    is_correct = result['correct']
    if is_correct:
        correct += 1
    total += 1

    results_detail.append({
        'question_id': qid,
        'question': question_clean,
        'prediction': pred_text,
        'references': refs,
        'max_logit': float(max_logit),
        'correct': is_correct,
    })

    if total % 50 == 0:
        print(f"  Scored {total}/500 ... running accuracy: {correct/total*100:.1f}%")

accuracy = correct / total if total > 0 else 0

print(f"\n{'=' * 60}")
print(f"ZERO-SHOT BASELINE RESULTS")
print(f"{'=' * 60}")
print(f"Model: Qwen2.5-VL-3B-Instruct (no fine-tuning)")
print(f"Test questions: {total}")
print(f"Correct (Lingo-Judge): {correct}")
print(f"Accuracy: {accuracy*100:.2f}%")
print(f"Inference time: {t_infer/60:.1f} min")
print(f"\nFor reference:")
print(f"  GPT-4V zero-shot: 59.6%")
print(f"  LingoQA baseline (fine-tuned Vicuna-7B): 60.8%")
print(f"  Human (multi-frame): 96.6%")

# Save results
metrics = {
    'model': 'Qwen/Qwen2.5-VL-3B-Instruct',
    'fine_tuned': False,
    'method': 'zero-shot',
    'test_questions': total,
    'correct': correct,
    'accuracy': accuracy,
    'inference_time_min': round(t_infer / 60, 1),
    'image_max_pixels': 50176,
    'system_prompt': 'Answer the question about the driving scene concisely in 1-2 sentences. Be direct and factual.',
}

metrics_file = 'results/metrics/qwen2.5-3b_vqa_zeroshot_baseline.json'
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"\nMetrics saved to {metrics_file}")

# Save detailed results
detail_file = 'results/metrics/qwen2.5-3b_vqa_zeroshot_detail.json'
with open(detail_file, 'w') as f:
    json.dump(results_detail, f, indent=2)
print(f"Detailed results saved to {detail_file}")

# Show some example predictions
print(f"\nSample predictions:")
for r in results_detail[:5]:
    mark = "✓" if r['correct'] else "✗"
    print(f"\n  [{mark}] Q: {r['question'][:80]}")
    print(f"      Pred: {r['prediction'][:80]}")
    print(f"      Ref:  {r['references'][0][:80]}")
    print(f"      Logit: {r['max_logit']:.4f}")
