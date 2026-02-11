"""
Export all training results for Qwen2.5-VL-3B grounding experiment
into a clean, structured JSON for thesis visualizations.

Outputs:
  results/metrics/qwen2.5-3b_grounding_qlora_full_results.json

Contains:
  - Per-step training loss + learning rate (for loss curves)
  - Per-step eval loss (for val loss curve)
  - Per-checkpoint AP50/mAP/IoU metrics (for metric progression plots)
  - Test set official results
  - Experiment config summary
"""
import json
import os

PROJECT = '.'
CKPT_DIR = os.path.join(PROJECT, 'results/checkpoints/qwen2.5-3b_grounding_qlora')

# 1. Load trainer_state.json (has full training log history)
state = json.load(open(os.path.join(CKPT_DIR, 'trainer_state.json')))
history = state.get('log_history', [])

# Extract training losses (every logging_steps)
training_losses = []
for entry in history:
    if 'loss' in entry and 'eval_loss' not in entry:
        training_losses.append({
            'step': entry['step'],
            'loss': entry['loss'],
            'learning_rate': entry.get('lr', entry.get('learning_rate', None)),
            'epoch': entry.get('epoch', None),
            'grad_norm': entry.get('grad_norm', None),
        })

# Extract eval losses
eval_losses = []
for entry in history:
    if 'eval_loss' in entry:
        eval_losses.append({
            'step': entry['step'],
            'eval_loss': entry['eval_loss'],
            'epoch': entry.get('epoch', None),
            'eval_runtime': entry.get('eval_runtime', None),
        })

print(f"Training loss entries: {len(training_losses)}")
print(f"Eval loss entries: {len(eval_losses)}")

# 2. Load task metrics (AP50 at each eval checkpoint)
task_metrics = json.load(open(os.path.join(CKPT_DIR, 'task_metrics_log.json')))
print(f"Task metric checkpoints: {len(task_metrics)}")

# 3. Load test set official results
test_metrics_file = os.path.join(PROJECT, 'results/metrics/qwen2.5-3b_grounding_qlora_test_official.json')
test_metrics = json.load(open(test_metrics_file)) if os.path.exists(test_metrics_file) else None

# 4. Load train_results.json and all_results.json
train_results = {}
for fname in ['train_results.json', 'all_results.json', 'eval_results.json']:
    fpath = os.path.join(CKPT_DIR, fname)
    if os.path.exists(fpath):
        train_results[fname] = json.load(open(fpath))

# 5. Build the complete results document
results = {
    'experiment': {
        'name': 'qwen2.5-3b_grounding_qlora',
        'model': 'Qwen/Qwen2.5-VL-3B-Instruct',
        'task': 'visual_grounding',
        'dataset': 'Talk2Car',
        'method': 'QLoRA (4-bit NF4)',
        'lora_rank': 16,
        'lora_alpha': 32,
        'learning_rate': 1e-4,
        'scheduler': 'cosine',
        'warmup_ratio': 0.05,
        'effective_batch_size': 16,
        'optimizer': 'paged_adamw_8bit',
        'num_train_epochs': 3,
        'total_steps': state.get('global_step', 1566),
        'eval_steps': 200,
        'train_samples': 8349,
        'val_samples': 1163,
        'test_samples': 2447,
        'best_checkpoint': 'checkpoint-1200',
        'best_val_ap50': 0.7231,
    },
    'training_loss_curve': training_losses,
    'eval_loss_curve': eval_losses,
    'val_metrics_per_checkpoint': task_metrics,
    'test_metrics_official': test_metrics,
    'summary_results': train_results,
    'trainer_state_metadata': {
        'best_global_step': state.get('best_global_step'),
        'best_metric': state.get('best_metric'),
        'best_model_checkpoint': state.get('best_model_checkpoint'),
        'total_flos': state.get('total_flos'),
        'num_input_tokens_seen': state.get('num_input_tokens_seen'),
    }
}

# Save
output_file = os.path.join(PROJECT, 'results/metrics/qwen2.5-3b_grounding_qlora_full_results.json')
with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nSaved to: {output_file}")
print(f"\nContents:")
print(f"  - training_loss_curve: {len(training_losses)} data points")
print(f"  - eval_loss_curve: {len(eval_losses)} data points")
print(f"  - val_metrics_per_checkpoint: {len(task_metrics)} checkpoints")
print(f"  - test_metrics_official: {'yes' if test_metrics else 'no'}")

# Print summary for user
print(f"\n{'='*60}")
print(f"EXPERIMENT SUMMARY: Qwen2.5-VL-3B Grounding QLoRA")
print(f"{'='*60}")
print(f"Total training steps: {state.get('global_step', 'N/A')}")
print(f"Training loss: {training_losses[0]['loss']:.4f} (step {training_losses[0]['step']}) -> {training_losses[-1]['loss']:.4f} (step {training_losses[-1]['step']})")
if eval_losses:
    print(f"Eval loss: {eval_losses[0]['eval_loss']:.4f} (step {eval_losses[0]['step']}) -> {eval_losses[-1]['eval_loss']:.4f} (step {eval_losses[-1]['step']})")
print(f"\nVal AP50 progression:")
for m in task_metrics:
    step = m['step']
    ap50 = m['AP50']
    marker = ' <-- best' if abs(ap50 - 0.7231) < 0.001 else ''
    print(f"  Step {step:5d}: AP50 = {ap50*100:.2f}%{marker}")
if test_metrics:
    print(f"\nTest set (official protocol):")
    print(f"  AP50: {test_metrics['AP50']*100:.2f}%")
    print(f"  mAP:  {test_metrics['AP50_95']*100:.2f}%")
    print(f"  IoU:  {test_metrics['mean_iou']:.4f}")
