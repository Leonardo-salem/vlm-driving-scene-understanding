"""Run inference on grounding test set and compute AP50."""
import argparse, subprocess, sys, os, json, yaml, shutil

# Repository root. Defaults to the parent of scripts/, so the script works
# from any checkout; override with AD_VLM_PROJECT if running elsewhere.
PROJECT = os.environ.get(
    'AD_VLM_PROJECT',
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

MODEL_REGISTRY = {
    'qwen2.5-3b': {
        'model_name_or_path': 'Qwen/Qwen2.5-VL-3B-Instruct',
        'template': 'qwen2_vl',
        'checkpoint_dir': 'qwen2.5-3b_grounding_qlora',
    },
    'qwen3-2b': {
        'model_name_or_path': 'Qwen/Qwen3-VL-2B-Instruct',
        'template': 'qwen3_vl',
        'checkpoint_dir': 'qwen3-2b_grounding_qlora',
    },
    'qwen3-4b': {
        'model_name_or_path': 'Qwen/Qwen3-VL-4B-Instruct',
        'template': 'qwen3_vl',
        'checkpoint_dir': 'qwen3-4b_grounding_qlora',
    },
}

def main():
    parser = argparse.ArgumentParser(description='Evaluate grounding on test set')
    parser.add_argument('--model', required=True, choices=MODEL_REGISTRY.keys(),
                        help='Model to evaluate (e.g. qwen3-4b)')
    parser.add_argument('--checkpoint', required=True, type=int,
                        help='Checkpoint step number (e.g. 1200)')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size for inference (default: 4)')
    parser.add_argument('--precision', choices=['4bit', 'bf16'], default='4bit',
                        help='Weight precision used at inference. 4bit loads the '
                             'base model with bitsandbytes NF4 (matches training); '
                             'bf16 loads full bf16 weights and scores several '
                             'points higher (default: 4bit)')
    args = parser.parse_args()

    model_info = MODEL_REGISTRY[args.model]
    suffix = '' if args.precision == '4bit' else f'_{args.precision}'
    checkpoint_path = f'results/checkpoints/{model_info["checkpoint_dir"]}/checkpoint-{args.checkpoint}'
    pred_output = f'results/predictions/{model_info["checkpoint_dir"]}_test_step{args.checkpoint}{suffix}.json'
    metrics_output = f'results/metrics/{model_info["checkpoint_dir"]}_test_step{args.checkpoint}{suffix}_metrics.json'
    pred_tmp_dir = f'results/predictions/grounding_test_tmp_{args.model}{suffix}'

    # Verify checkpoint exists
    full_ckpt = os.path.join(PROJECT, checkpoint_path)
    if not os.path.exists(full_ckpt):
        print(f'ERROR: Checkpoint not found: {full_ckpt}')
        sys.exit(1)

    # Build inference YAML
    infer_config = {
        'model_name_or_path': model_info['model_name_or_path'],
        'adapter_name_or_path': checkpoint_path,
        'template': model_info['template'],
        'finetuning_type': 'lora',
        'dataset_dir': 'data',
        'eval_dataset': 'grounding_test',
        'cutoff_len': 2048,
        'preprocessing_num_workers': 8,
        'output_dir': pred_tmp_dir,
        'predict_with_generate': True,
        'max_new_tokens': 128,
        'per_device_eval_batch_size': args.batch_size,
        'bf16': True,
        'flash_attn': 'auto',
        'do_predict': True,
    }

    if args.precision == '4bit':
        infer_config['quantization_bit'] = 4
        infer_config['quantization_method'] = 'bitsandbytes'

    os.makedirs(f'{PROJECT}/results/predictions', exist_ok=True)
    os.makedirs(f'{PROJECT}/results/metrics', exist_ok=True)
    config_path = f'{PROJECT}/results/predictions/grounding_test_infer_{args.model}{suffix}.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(infer_config, f, default_flow_style=False)

    print(f'=== Grounding Test Eval: {args.model} checkpoint-{args.checkpoint} ===')
    print(f'Model: {model_info["model_name_or_path"]}')
    print(f'Checkpoint: {checkpoint_path}')
    print(f'Test samples: 2447')
    print(f'Config: {config_path}')
    print()

    # Run inference
    result = subprocess.run(
        ['llamafactory-cli', 'train', config_path],
        cwd=PROJECT
    )

    if result.returncode != 0:
        print(f'ERROR: Inference failed with code {result.returncode}')
        sys.exit(1)

    # Find predictions file
    pred_file = os.path.join(PROJECT, pred_tmp_dir, 'generated_predictions.jsonl')
    if not os.path.exists(pred_file):
        print(f'ERROR: No predictions at {pred_file}')
        sys.exit(1)

    # Copy predictions
    full_pred_output = os.path.join(PROJECT, pred_output)
    shutil.copy(pred_file, full_pred_output)
    print(f'Predictions saved to {pred_output}')

    # Run evaluation
    print('\nComputing AP50 on test set...')
    eval_result = subprocess.run(
        [sys.executable, 'evaluation/eval_grounding.py',
         '--predictions', pred_output,
         '--output', metrics_output],
        cwd=PROJECT
    )
    if eval_result.returncode != 0:
        print(f'ERROR: AP50 computation failed with code {eval_result.returncode}')
        sys.exit(1)

    # Print results
    full_metrics = os.path.join(PROJECT, metrics_output)
    if os.path.exists(full_metrics):
        metrics = json.load(open(full_metrics))
        print(f'\n=== TEST SET RESULTS: {args.model} checkpoint-{args.checkpoint} '
              f'({args.precision}) ===')
        print(f'AP50:           {metrics["AP50"] * 100:.2f}%')
        print(f'mAP (AP50..95): {metrics["AP50_95"] * 100:.2f}%')
        print(f'Mean IoU:       {metrics["mean_iou"]:.4f}')
        print(f'Parse rate:     {metrics["parse_success_rate"] * 100:.1f}%')
        print(f'Total samples:  {metrics["total_samples"]}')
    else:
        print(f'WARNING: Metrics file not found at {full_metrics}')

if __name__ == '__main__':
    main()
