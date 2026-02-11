"""
Config Generator: Produces all experiment YAML configs for the full model x task x method matrix.

Usage:
    python scripts/config_generator.py                    # Generate all configs
    python scripts/config_generator.py --method qlora     # Only QLoRA configs
    python scripts/config_generator.py --model qwen2.5-3b # Only one model
    python scripts/config_generator.py --task grounding   # Only one task
"""

import argparse
import os
import yaml
from itertools import product
from pathlib import Path

# ============================================================================
# MODEL REGISTRY — Add new models here (one dict entry = full support)
# ============================================================================

MODELS = {
    "qwen2.5-3b": {
        "model_name_or_path": "Qwen/Qwen2.5-VL-3B-Instruct",
        "template": "qwen2_vl",
        "batch_size_qlora": 4,
        "batch_size_lora": 2,
        "grad_accum_qlora": 4,
        "grad_accum_lora": 8,
        "cutoff_len": 2048,
    },
    "qwen2.5-7b": {
        "model_name_or_path": "Qwen/Qwen2.5-VL-7B-Instruct",
        "template": "qwen2_vl",
        "batch_size_qlora": 2,
        "batch_size_lora": 1,
        "grad_accum_qlora": 8,
        "grad_accum_lora": 16,
        "cutoff_len": 2048,
    },
    "qwen3-2b": {
        "model_name_or_path": "Qwen/Qwen3-VL-2B-Instruct",
        "template": "qwen3_vl",
        "batch_size_qlora": 4,
        "batch_size_lora": 4,
        "grad_accum_qlora": 4,
        "grad_accum_lora": 4,
        "cutoff_len": 2048,
    },
    "qwen3-4b": {
        "model_name_or_path": "Qwen/Qwen3-VL-4B-Instruct",
        "template": "qwen3_vl",
        "batch_size_qlora": 4,
        "batch_size_lora": 2,
        "grad_accum_qlora": 4,
        "grad_accum_lora": 8,
        "cutoff_len": 2048,
    },
    "qwen3-8b": {
        "model_name_or_path": "Qwen/Qwen3-VL-8B-Instruct",
        "template": "qwen3_vl",
        "batch_size_qlora": 2,
        "batch_size_lora": 1,
        "grad_accum_qlora": 8,
        "grad_accum_lora": 16,
        "cutoff_len": 2048,
    },
    "qwen3-32b": {
        "model_name_or_path": "Qwen/Qwen3-VL-32B-Instruct",
        "template": "qwen3_vl",
        "batch_size_qlora": 1,
        "batch_size_lora": 1,
        "grad_accum_qlora": 16,
        "grad_accum_lora": 16,
        "cutoff_len": 1536,
    },
}

# ============================================================================
# TASK REGISTRY — Add new tasks here
# ============================================================================

TASKS = {
    "grounding": {
        "dataset_train": "grounding_train",
        "dataset_val": "grounding_val",
        "num_train_epochs": 3,
        "description": "Visual grounding (referring object detection)",
    },
    "vqa": {
        "dataset_train": "vqa_train",
        "dataset_val": "vqa_val",
        "num_train_epochs": 2,
        "description": "Visual question answering for driving scenes",
    },
    "trajectory": {
        "dataset_train": "trajectory_train",
        "dataset_val": "trajectory_val",
        "num_train_epochs": 3,
        "description": "Scene reasoning + trajectory prediction",
    },
    "multitask": {
        "dataset_train": "multitask_train",
        "dataset_val": "multitask_val",
        "num_train_epochs": 2,
        "description": "Unified multi-task (grounding + VQA + trajectory)",
    },
}

# ============================================================================
# METHOD REGISTRY — Add new training methods here
# ============================================================================

METHODS = {
    "qlora": {
        "finetuning_type": "lora",
        "quantization_bit": 4,
        "quantization_method": "bitsandbytes",
        "lora_target": "all",
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "learning_rate": 1.0e-4,
        "optim": "paged_adamw_8bit",
        "bf16": True,
    },
    "lora_bf16": {
        "finetuning_type": "lora",
        "lora_target": "all",
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "learning_rate": 1.0e-4,
        "optim": "adamw_torch",
        "bf16": True,
    },
}

# ============================================================================
# SHARED CONFIG — Common parameters across all experiments
# ============================================================================

SHARED_CONFIG = {
    "stage": "sft",
    "preprocessing_num_workers": 8,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "use_unsloth_gc": True,
    "flash_attn": "auto",
    "gradient_checkpointing": True,
    "logging_steps": 10,
    "save_steps": 200,
    "eval_strategy": "steps",
    "eval_steps": 200,
    "save_total_limit": 3,
    "report_to": "tensorboard",
    "seed": 42,
}


def generate_config(model_key: str, task_key: str, method_key: str) -> dict:
    """Generate a complete experiment config from model x task x method."""
    model = MODELS[model_key]
    task = TASKS[task_key]
    method = METHODS[method_key]

    is_qlora = method_key == "qlora"
    batch_key = "batch_size_qlora" if is_qlora else "batch_size_lora"
    accum_key = "grad_accum_qlora" if is_qlora else "grad_accum_lora"

    experiment_name = f"{model_key}_{task_key}_{method_key}"

    config = {}

    # Header comment (will be added as YAML comment)
    config["_comment"] = (
        f"Model: {model_key} | Task: {task_key} ({task['description']}) | Method: {method_key}"
    )

    # Shared
    config.update(SHARED_CONFIG)

    # Model
    config["model_name_or_path"] = model["model_name_or_path"]
    config["template"] = model["template"]

    # Method
    config["finetuning_type"] = method["finetuning_type"]
    if "quantization_bit" in method:
        config["quantization_bit"] = method["quantization_bit"]
    if "quantization_method" in method:
        config["quantization_method"] = method["quantization_method"]
    if "lora_target" in method:
        config["lora_target"] = method["lora_target"]
    if "lora_rank" in method:
        config["lora_rank"] = method["lora_rank"]
    if "lora_alpha" in method:
        config["lora_alpha"] = method["lora_alpha"]
    if "lora_dropout" in method:
        config["lora_dropout"] = method["lora_dropout"]
    config["learning_rate"] = method["learning_rate"]
    config["optim"] = method["optim"]
    config["bf16"] = method["bf16"]

    # Data
    config["dataset"] = task["dataset_train"]
    config["eval_dataset"] = task["dataset_val"]
    config["cutoff_len"] = model["cutoff_len"]

    # Training
    config["output_dir"] = f"results/checkpoints/{experiment_name}"
    config["per_device_train_batch_size"] = model[batch_key]
    config["per_device_eval_batch_size"] = model[batch_key]
    config["gradient_accumulation_steps"] = model[accum_key]
    config["num_train_epochs"] = task["num_train_epochs"]

    # Remove internal comment key
    comment = config.pop("_comment")

    return config, comment, experiment_name


def generate_inference_config(model_key: str, task_key: str, method_key: str) -> dict:
    """Generate an inference config for a trained model."""
    model = MODELS[model_key]
    experiment_name = f"{model_key}_{task_key}_{method_key}"

    config = {
        "model_name_or_path": model["model_name_or_path"],
        "adapter_name_or_path": f"results/checkpoints/{experiment_name}",
        "template": model["template"],
        "finetuning_type": "lora",
    }

    return config, experiment_name


def write_yaml(config: dict, filepath: str, comment: str = ""):
    """Write config dict to YAML file with optional header comment."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        if comment:
            f.write(f"### {comment} ###\n\n")
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return filepath


def main():
    parser = argparse.ArgumentParser(description="Generate experiment configs")
    parser.add_argument("--model", type=str, default=None,
                        choices=list(MODELS.keys()),
                        help="Generate configs for a specific model only")
    parser.add_argument("--task", type=str, default=None,
                        choices=list(TASKS.keys()),
                        help="Generate configs for a specific task only")
    parser.add_argument("--method", type=str, default=None,
                        choices=list(METHODS.keys()),
                        help="Generate configs for a specific method only")
    parser.add_argument("--output-dir", type=str, default="configs",
                        help="Output directory for configs")
    parser.add_argument("--inference", action="store_true",
                        help="Also generate inference configs")
    args = parser.parse_args()

    models = [args.model] if args.model else list(MODELS.keys())
    tasks = [args.task] if args.task else list(TASKS.keys())
    methods = [args.method] if args.method else list(METHODS.keys())

    generated = []

    for model_key, task_key, method_key in product(models, tasks, methods):
        # Generate training config
        config, comment, name = generate_config(model_key, task_key, method_key)
        filepath = os.path.join(args.output_dir, "experiments", f"{name}.yaml")
        write_yaml(config, filepath, comment)
        generated.append(filepath)

        # Generate inference config if requested
        if args.inference:
            inf_config, inf_name = generate_inference_config(model_key, task_key, method_key)
            inf_filepath = os.path.join(args.output_dir, "inference", f"{inf_name}.yaml")
            write_yaml(inf_config, inf_filepath, f"Inference: {comment}")
            generated.append(inf_filepath)

    print(f"Generated {len(generated)} config files:")
    for f in sorted(generated):
        print(f"  {f}")

    # Summary
    n_train = len(models) * len(tasks) * len(methods)
    print(f"\nExperiment matrix: {len(models)} models x {len(tasks)} tasks x {len(methods)} methods = {n_train} experiments")
    print(f"\nModels: {', '.join(models)}")
    print(f"Tasks: {', '.join(tasks)}")
    print(f"Methods: {', '.join(methods)}")


if __name__ == "__main__":
    main()
