#!/usr/bin/env python3
"""
Train automatic router to classify questions as Scenery vs Action.
Uses DistilBERT for fast, accurate text classification.

Router learns from training data labels (automatic, no manual labeling needed).
"""

import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.model_selection import train_test_split
import numpy as np
from datasets import load_metric

class QuestionDataset(Dataset):
    """Dataset for question classification."""
    def __init__(self, questions, labels, tokenizer, max_length=128):
        self.questions = questions
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        question = str(self.questions[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            question,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def compute_metrics(eval_pred):
    """Compute accuracy metric."""
    metric = load_metric("accuracy")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenery_parquet', default='/data/lingoqa/scenery/train.parquet')
    ap.add_argument('--action_parquet', default='/data/lingoqa/action/train.parquet')
    ap.add_argument('--output_dir', default='/home/ubuntu/router_model')
    ap.add_argument('--model_name', default='distilbert-base-uncased')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--max_samples', type=int, default=50000,
                    help='Max samples per class to speed up training')
    args = ap.parse_args()

    print("=" * 80)
    print("ROUTER TRAINING - Scenery vs Action Classifier")
    print("=" * 80)

    # Load Scenery data
    print(f"\nLoading Scenery data from {args.scenery_parquet}...")
    scenery_df = pd.read_parquet(args.scenery_parquet)
    scenery_questions = scenery_df['question'].tolist()
    scenery_labels = [0] * len(scenery_questions)  # Label 0 = Scenery
    print(f"✓ Loaded {len(scenery_questions)} Scenery questions")

    # Load Action data
    print(f"\nLoading Action data from {args.action_parquet}...")
    action_df = pd.read_parquet(args.action_parquet)
    action_questions = action_df['question'].tolist()
    action_labels = [1] * len(action_questions)  # Label 1 = Action
    print(f"✓ Loaded {len(action_questions)} Action questions")

    # Sample if too large
    if len(scenery_questions) > args.max_samples:
        print(f"\nDownsampling Scenery to {args.max_samples} samples...")
        indices = np.random.choice(len(scenery_questions), args.max_samples, replace=False)
        scenery_questions = [scenery_questions[i] for i in indices]
        scenery_labels = [scenery_labels[i] for i in indices]

    if len(action_questions) > args.max_samples:
        print(f"Downsampling Action to {args.max_samples} samples...")
        indices = np.random.choice(len(action_questions), args.max_samples, replace=False)
        action_questions = [action_questions[i] for i in indices]
        action_labels = [action_labels[i] for i in indices]

    # Combine datasets
    all_questions = scenery_questions + action_questions
    all_labels = scenery_labels + action_labels

    print(f"\n✓ Total training samples: {len(all_questions)}")
    print(f"  - Scenery (label=0): {sum(1 for l in all_labels if l == 0)}")
    print(f"  - Action (label=1): {sum(1 for l in all_labels if l == 1)}")

    # Train/val split
    print("\nSplitting into train/val (90/10)...")
    train_q, val_q, train_l, val_l = train_test_split(
        all_questions, all_labels,
        test_size=0.1,
        random_state=42,
        stratify=all_labels
    )

    print(f"✓ Train samples: {len(train_q)}")
    print(f"✓ Val samples: {len(val_q)}")

    # Load tokenizer and model
    print(f"\nLoading {args.model_name}...")
    tokenizer = DistilBertTokenizer.from_pretrained(args.model_name)
    model = DistilBertForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2  # Binary: Scenery vs Action
    )

    # Create datasets
    train_dataset = QuestionDataset(train_q, train_l, tokenizer)
    val_dataset = QuestionDataset(val_q, val_l, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    print("\n" + "=" * 80)
    print("Starting router training...")
    print("=" * 80)

    # Train
    trainer.train()

    # Evaluate
    print("\n" + "=" * 80)
    print("Final evaluation...")
    print("=" * 80)
    results = trainer.evaluate()

    print(f"\n✓ Validation Accuracy: {results['eval_accuracy']:.4f}")

    # Save model and tokenizer
    model.save_pretrained(f"{args.output_dir}/best_model")
    tokenizer.save_pretrained(f"{args.output_dir}/best_model")

    print(f"\n✓ Router model saved to: {args.output_dir}/best_model")
    print("\nRouter training complete!")

    # Test inference
    print("\n" + "=" * 80)
    print("Testing inference...")
    print("=" * 80)

    model.eval()
    test_questions = [
        "Is there a traffic light? If yes, what color is displayed?",  # Scenery
        "How many pedestrians can be seen?",  # Scenery
        "What is the current action and its justification?",  # Action
        "Why are you slowing down?",  # Action
        "Are there any cyclists on the road?",  # Scenery
        "What should be your ideal speed and steering behavior?",  # Action
    ]

    print("\nTest predictions:")
    for question in test_questions:
        inputs = tokenizer(question, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=-1).item()
            confidence = torch.softmax(outputs.logits, dim=-1)[0][pred].item()

        label_name = "Scenery" if pred == 0 else "Action"
        print(f"  [{label_name:7s}] ({confidence:.2%}) {question}")

    print("\n✓ Router ready for use in eval_with_router.py!")


if __name__ == '__main__':
    main()
