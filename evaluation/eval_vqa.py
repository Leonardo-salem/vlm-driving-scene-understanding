"""
Evaluate VQA (Visual Question Answering) predictions.

Primary metric: LingoJudge (wayveai/Lingo-Judge) — DeBERTa-v3 classifier
    - Trained on LingoQA human annotations, 95% accuracy vs human labels
    - Spearman 0.950, Pearson 0.993 correlation with human evaluation
    - Much more reliable than BLEU/ROUGE for driving VQA (see LingoQA paper Table 1)

Secondary metrics: BLEU-4, ROUGE-L, exact match, yes/no accuracy

LingoJudge evaluation:
    - Input: "[CLS]\\nQuestion: {q}\\nAnswer: {ref}\\nStudent: {pred}"
    - Correct if logit > 0.0 (sigmoid > 0.5)
    - Multi-reference: max score across all reference answers
    - Score: accuracy = fraction of questions judged correct

Predictions format (for LingoJudge benchmark):
    CSV with columns: question_id, segment_id, answer (500 rows)

Usage:
    # Full evaluation with LingoJudge (requires GPU):
    python evaluation/eval_vqa.py \\
        --predictions results/predictions/qwen2.5-3b_vqa.json \\
        --references data/processed/vqa_test_refs.json \\
        --output results/metrics/qwen2.5-3b_vqa_metrics.json

    # LingoJudge benchmark mode (from predictions CSV):
    python evaluation/eval_vqa.py \\
        --predictions-csv results/predictions/qwen2.5-3b_vqa_predictions.csv \\
        --references data/processed/vqa_test_refs.json \\
        --output results/metrics/qwen2.5-3b_vqa_metrics.json

    # Without LingoJudge (BLEU/ROUGE only, no GPU needed):
    python evaluation/eval_vqa.py \\
        --predictions results/predictions/qwen2.5-3b_vqa.json \\
        --no-lingo-judge
"""

import argparse
import json
import os
import re
import string

import numpy as np


# ============================================================
# LingoJudge (Primary Metric)
# ============================================================

class LingoJudge:
    """LingoJudge evaluator using wayveai/Lingo-Judge model.

    Based on the official LingoQA benchmark code:
    https://github.com/wayveai/LingoQA/blob/main/benchmark/judge.py
    """

    def __init__(self, model_name="wayveai/Lingo-Judge", device="cuda:0", max_length=128):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            raise ImportError("transformers and torch required: pip install transformers torch")

        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval().to(device)

    @staticmethod
    def preprocess(text):
        """Lowercase and strip whitespace (matches official implementation)."""
        return str(text).lower().strip()

    def score_single(self, question, references, prediction):
        """Score a single prediction against multiple references.

        Returns the max score across references (Equation 1 from LingoQA paper).
        """
        import torch

        prediction = self.preprocess(prediction)
        texts = [
            f"{self.tokenizer.cls_token}\nQuestion: {question}\n"
            f"Answer: {self.preprocess(ref)}\nStudent: {prediction}"
            for ref in references
        ]

        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_length
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.squeeze(-1)

        max_logit = logits.max().item()
        probability = torch.sigmoid(torch.tensor(max_logit)).item()
        correct = max_logit > 0.0

        return {
            "score": max_logit,
            "probability": probability,
            "correct": correct,
        }

    def evaluate(self, questions, references_list, predictions):
        """Evaluate a batch of predictions.

        Args:
            questions: list of question strings
            references_list: list of lists of reference answer strings
            predictions: list of prediction strings

        Returns:
            dict with LingoJudge accuracy and per-question results
        """
        results = []
        for q, refs, pred in zip(questions, references_list, predictions):
            result = self.score_single(q, refs, pred)
            results.append(result)

        n_correct = sum(1 for r in results if r["correct"])
        accuracy = n_correct / len(results) if results else 0.0

        return {
            "lingo_judge_accuracy": accuracy,
            "lingo_judge_correct": n_correct,
            "lingo_judge_total": len(results),
            "lingo_judge_mean_probability": float(np.mean([r["probability"] for r in results])),
            "per_question": results,
        }


# ============================================================
# Secondary Metrics (BLEU, ROUGE, Exact Match)
# ============================================================

def normalize_answer(text):
    """Normalize text for comparison: lowercase, strip punctuation/articles."""
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_bleu4(pred, gt):
    """Compute BLEU-4 score between prediction and ground truth."""
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    except ImportError:
        return None

    pred_tokens = normalize_answer(pred).split()
    gt_tokens = normalize_answer(gt).split()

    if not gt_tokens or not pred_tokens:
        return 0.0

    smoothing = SmoothingFunction().method1
    try:
        return sentence_bleu(
            [gt_tokens], pred_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothing,
        )
    except Exception:
        return 0.0


def compute_rouge_l(pred, gt):
    """Compute ROUGE-L F1 score."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return None

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(gt, pred)
    return scores["rougeL"].fmeasure


def evaluate_secondary_metrics(predictions_with_gt):
    """Compute BLEU-4, ROUGE-L, exact match, yes/no accuracy.

    Args:
        predictions_with_gt: list of dicts with 'prediction', 'ground_truth',
                            and optionally 'question'
    """
    bleu_scores = []
    rouge_scores = []
    exact_matches = []
    yn_correct = []

    for item in predictions_with_gt:
        pred_text = item.get("prediction", "")
        gt_text = item.get("ground_truth", "")

        if not pred_text or not gt_text:
            continue

        exact_matches.append(float(normalize_answer(pred_text) == normalize_answer(gt_text)))

        # Yes/No accuracy
        gt_norm = normalize_answer(gt_text)
        if gt_norm in ("yes", "no"):
            pred_first = normalize_answer(pred_text).split()[0] if pred_text.strip() else ""
            yn_correct.append(float(pred_first == gt_norm or normalize_answer(pred_text) == gt_norm))

        bleu = compute_bleu4(pred_text, gt_text)
        if bleu is not None:
            bleu_scores.append(bleu)

        rouge = compute_rouge_l(pred_text, gt_text)
        if rouge is not None:
            rouge_scores.append(rouge)

    metrics = {
        "exact_match": float(np.mean(exact_matches)) if exact_matches else 0,
        "evaluated_samples": len(exact_matches),
    }

    if bleu_scores:
        metrics["BLEU-4"] = float(np.mean(bleu_scores))
    if rouge_scores:
        metrics["ROUGE-L"] = float(np.mean(rouge_scores))
    if yn_correct:
        metrics["yes_no_accuracy"] = float(np.mean(yn_correct))
        metrics["yes_no_total"] = len(yn_correct)

    return metrics


# ============================================================
# Main
# ============================================================

def load_predictions_json(path):
    """Load predictions from JSON (ShareGPT format with prediction field)."""
    with open(path) as f:
        data = json.load(f)
    return data


def load_predictions_csv(path):
    """Load predictions from LingoJudge benchmark CSV format."""
    import pandas as pd
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def load_references(path):
    """Load references from vqa_test_refs.json."""
    with open(path) as f:
        data = json.load(f)
    # Build lookup: (question_id, segment_id) -> {question, references}
    ref_map = {}
    for item in data:
        key = (item["question_id"], item.get("segment_id", ""))
        ref_map[key] = {
            "question": item["question"],
            "references": item["references"],
        }
    return ref_map


def main():
    parser = argparse.ArgumentParser(description="Evaluate VQA predictions")
    parser.add_argument("--predictions", type=str, default=None,
                        help="Path to predictions JSON (ShareGPT format)")
    parser.add_argument("--predictions-csv", type=str, default=None,
                        help="Path to predictions CSV (LingoJudge benchmark format)")
    parser.add_argument("--references", type=str, default=None,
                        help="Path to references JSON (vqa_test_refs.json)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for metrics JSON")
    parser.add_argument("--no-lingo-judge", action="store_true",
                        help="Skip LingoJudge evaluation (secondary metrics only)")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device for LingoJudge model (default: cuda:0)")
    args = parser.parse_args()

    if not args.predictions and not args.predictions_csv:
        parser.error("Must provide either --predictions or --predictions-csv")

    all_metrics = {}

    # === LingoJudge evaluation ===
    if not args.no_lingo_judge and args.references:
        print("Loading references...")
        ref_map = load_references(args.references)

        # Load predictions
        if args.predictions_csv:
            preds = load_predictions_csv(args.predictions_csv)
        elif args.predictions:
            preds = load_predictions_json(args.predictions)
        else:
            preds = []

        # Match predictions to references
        questions = []
        references_list = []
        predictions = []
        matched = 0

        for p in preds:
            qid = p.get("question_id", "")
            sid = p.get("segment_id", "")
            pred_text = p.get("answer", p.get("prediction", ""))

            key = (qid, sid)
            if key in ref_map:
                ref = ref_map[key]
                questions.append(ref["question"])
                references_list.append(ref["references"])
                predictions.append(pred_text)
                matched += 1

        print(f"Matched {matched}/{len(preds)} predictions to references")

        if matched > 0:
            print(f"Running LingoJudge on {matched} predictions...")
            judge = LingoJudge(device=args.device)
            lj_results = judge.evaluate(questions, references_list, predictions)

            all_metrics["lingo_judge_accuracy"] = lj_results["lingo_judge_accuracy"]
            all_metrics["lingo_judge_correct"] = lj_results["lingo_judge_correct"]
            all_metrics["lingo_judge_total"] = lj_results["lingo_judge_total"]
            all_metrics["lingo_judge_mean_probability"] = lj_results["lingo_judge_mean_probability"]

            print(f"\n=== LingoJudge Results ===")
            print(f"Accuracy: {lj_results['lingo_judge_accuracy']:.4f} "
                  f"({lj_results['lingo_judge_correct']}/{lj_results['lingo_judge_total']})")
            print(f"Mean probability: {lj_results['lingo_judge_mean_probability']:.4f}")

            # Also compute secondary metrics against first reference
            secondary_input = [
                {
                    "prediction": pred,
                    "ground_truth": refs[0],
                    "question": q,
                }
                for q, refs, pred in zip(questions, references_list, predictions)
            ]
            secondary = evaluate_secondary_metrics(secondary_input)
            all_metrics.update(secondary)
        else:
            print("WARNING: No predictions matched references. "
                  "Check question_id/segment_id fields.")

    # === Secondary metrics only (from JSON predictions) ===
    elif args.predictions:
        preds = load_predictions_json(args.predictions)
        # Expect each item has 'prediction' and 'ground_truth'
        secondary = evaluate_secondary_metrics(preds)
        all_metrics.update(secondary)

    # Print secondary metrics
    if "BLEU-4" in all_metrics:
        print(f"BLEU-4:    {all_metrics['BLEU-4']:.4f}")
    if "ROUGE-L" in all_metrics:
        print(f"ROUGE-L:   {all_metrics['ROUGE-L']:.4f}")
    if "exact_match" in all_metrics:
        print(f"Exact match: {all_metrics['exact_match']:.4f}")
    if "yes_no_accuracy" in all_metrics:
        print(f"Yes/No acc:  {all_metrics['yes_no_accuracy']:.4f} "
              f"({all_metrics.get('yes_no_total', 0)} questions)")

    # Save
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"\nMetrics saved to: {args.output}")

    return all_metrics


if __name__ == "__main__":
    main()
