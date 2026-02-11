"""
Score zero-shot VQA predictions with Lingo-Judge.
Inference already completed — this just runs the scoring.
"""
import json
import sys
import os
import time

PROJECT = '.'
PRED_FILE = 'results/predictions/vqa_zeroshot_baseline/generated_predictions.jsonl'
TEST_FILE = 'data/processed/vqa_test.json'
REFS_FILE = 'data/processed/vqa_test_refs.json'

os.chdir(PROJECT)

# Load predictions (same order as test data)
predictions = []
with open(PRED_FILE) as f:
    for line in f:
        predictions.append(json.loads(line.strip()))
print(f"Loaded {len(predictions)} predictions")

# Load test data
test_data = json.load(open(TEST_FILE))
print(f"Loaded {len(test_data)} test questions")

# Load refs: each entry has question_id + references (list of strings)
refs_data = json.load(open(REFS_FILE))
refs_by_qid = {}
for ref in refs_data:
    refs_by_qid[ref['question_id']] = ref['references']
print(f"Loaded refs for {len(refs_by_qid)} questions")

# Import Lingo-Judge
sys.path.insert(0, os.path.join(PROJECT, 'evaluation'))
from eval_vqa import LingoJudge

judge = LingoJudge()
print("Lingo-Judge model loaded")

# Score each prediction
correct = 0
total = 0
results_detail = []

t0 = time.time()
for sample, pred_obj in zip(test_data, predictions):
    qid = sample['question_id']
    question = sample['conversations'][0]['value']
    # Remove image tags and [VQA] prefix for clean question text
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

t_score = time.time() - t0
accuracy = correct / total if total > 0 else 0

print(f"\n{'=' * 60}")
print(f"ZERO-SHOT BASELINE RESULTS")
print(f"{'=' * 60}")
print(f"Model: Qwen2.5-VL-3B-Instruct (no fine-tuning)")
print(f"Test questions: {total}")
print(f"Correct (Lingo-Judge): {correct}")
print(f"Accuracy: {accuracy*100:.2f}%")
print(f"Scoring time: {t_score/60:.1f} min")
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
    'scoring_time_min': round(t_score / 60, 1),
    'image_max_pixels': 50176,
    'system_prompt': 'Answer the question about the driving scene concisely in 1-2 sentences. Be direct and factual.',
}

os.makedirs('results/metrics', exist_ok=True)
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
for r in results_detail[:10]:
    mark = "Y" if r['correct'] else "N"
    print(f"\n  [{mark}] Q: {r['question'][:80]}")
    print(f"      Pred: {r['prediction'][:80]}")
    print(f"      Ref:  {r['references'][0][:80]}")
    print(f"      Logit: {r['max_logit']:.4f}")
