"""
Convert LingoQA dataset to LLaMA-Factory ShareGPT format for driving VQA.

LingoQA is a VIDEO-based driving VQA dataset (ECCV 2024, Wayve):
- Each sample is a 4-second driving clip with 5 frames at 1Hz
- All 5 frames are used as multi-image input (temporal context matters:
  human accuracy drops 96.6% -> 81.8% with single frame)
- 413K QA pairs: action (265K) + scenery (149K)
- Evaluation: 500 questions with 2 reference answers each, scored by LingoJudge

Supports two output formats:
  --format video  (default): <video> tag with "videos" nested list -- enables
                  Qwen2.5-VL 3D RoPE temporal position encoding.
                  Training: multi-turn (groups QA pairs per clip, ~14x fewer tokenizations)
                  Val/Test: single-turn (for correct Lingo-Judge evaluation)
  --format image  (legacy):  5x <image> tags with "images" flat list

Usage:
    python scripts/data_processing/convert_lingoqa.py --format video
    python scripts/data_processing/convert_lingoqa.py --format image
"""

import argparse
import json
import os
import random
from collections import defaultdict

from tqdm import tqdm

try:
    import pandas as pd
except ImportError:
    print("pandas is required: pip install pandas pyarrow")
    raise

# System prompt for driving VQA (used in video format only)
SYSTEM_PROMPT = (
    "You are a helpful driving assistant. Answer the question based on the "
    "video frames from the vehicle's front camera."
)


def get_image_paths(row, category):
    """Build image paths relative to LLaMA-Factory data/ directory."""
    images = row.get("images", [])
    if images is None or len(images) == 0:
        return None
    return [os.path.join("raw/lingoqa", category, p) for p in images]


def build_multiturn_from_groups(groups):
    """Build multi-turn video conversations from pre-grouped QA pairs.

    Args:
        groups: dict of (seg_id, category) -> list of (question, answer, question_id, image_paths)

    Returns:
        list of ShareGPT-format multi-turn samples
    """
    samples = []
    for (seg_id, category), qa_pairs in tqdm(groups.items(), desc="Building multi-turn"):
        image_paths = qa_pairs[0][3]  # all pairs share same frames

        conversations = [{"from": "system", "value": SYSTEM_PROMPT}]
        valid_turns = 0

        for question, answer, qid, _ in qa_pairs:
            if not question or not answer:
                continue
            if valid_turns == 0:
                user_prompt = f"<video>\n[VQA] {question}"
            else:
                user_prompt = f"[VQA] {question}"
            conversations.append({"from": "human", "value": user_prompt})
            conversations.append({"from": "gpt", "value": answer})
            valid_turns += 1

        if valid_turns == 0:
            continue

        samples.append({
            "id": f"lingoqa_{category}_{seg_id}",
            "conversations": conversations,
            "videos": [image_paths],
        })

    return samples


def build_singleturn_from_groups(groups, fmt="video"):
    """Build single-turn samples from pre-grouped QA pairs.

    Args:
        groups: dict of (seg_id, category) -> list of (question, answer, question_id, image_paths)

    Returns:
        list of ShareGPT-format single-turn samples
    """
    samples = []
    for (seg_id, category), qa_pairs in groups.items():
        image_paths = qa_pairs[0][3]

        for question, answer, qid, _ in qa_pairs:
            if not question or not answer:
                continue

            if fmt == "video":
                conversations = [
                    {"from": "system", "value": SYSTEM_PROMPT},
                    {"from": "human", "value": f"<video>\n[VQA] {question}"},
                    {"from": "gpt", "value": answer},
                ]
                samples.append({
                    "id": f"lingoqa_{category}_{qid}",
                    "conversations": conversations,
                    "videos": [image_paths],
                })
            else:
                image_tags = "<image>" * len(image_paths)
                samples.append({
                    "id": f"lingoqa_{category}_{qid}",
                    "conversations": [
                        {"from": "human", "value": f"{image_tags}\n[VQA] {question}"},
                        {"from": "gpt", "value": answer},
                    ],
                    "images": image_paths,
                })

    return samples


def convert_test_sample(row, fmt="video"):
    """Convert a LingoQA evaluation sample to ShareGPT format (always single-turn)."""
    question = row["question"]
    question_id = row["question_id"]
    segment_id = row["segment_id"]
    images = row.get("images", [])

    if images is None or len(images) == 0:
        return None

    image_paths = [os.path.join("raw/lingoqa/evaluation", p) for p in images]

    if fmt == "video":
        return {
            "id": f"lingoqa_eval_{question_id}",
            "question_id": question_id,
            "segment_id": segment_id,
            "conversations": [
                {"from": "system", "value": SYSTEM_PROMPT},
                {"from": "human", "value": f"<video>\n[VQA] {question}"},
                {"from": "gpt", "value": ""},
            ],
            "videos": [image_paths],
        }
    else:
        image_tags = "<image>" * len(image_paths)
        return {
            "id": f"lingoqa_eval_{question_id}",
            "question_id": question_id,
            "segment_id": segment_id,
            "conversations": [
                {"from": "human", "value": f"{image_tags}\n[VQA] {question}"},
                {"from": "gpt", "value": ""},
            ],
            "images": image_paths,
        }


def main():
    parser = argparse.ArgumentParser(description="Convert LingoQA to ShareGPT format")
    parser.add_argument("--input-dir", type=str, default="data/raw/lingoqa",
                        help="Path to LingoQA raw data")
    parser.add_argument("--output-dir", type=str, default="data/processed",
                        help="Output directory for processed data")
    parser.add_argument("--format", type=str, default="video", choices=["video", "image"],
                        help="Output format: 'video' or 'image'")
    parser.add_argument("--val-ratio", type=float, default=0.05,
                        help="Fraction of clips to hold out for validation (default 0.05)")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Max training QA pairs total (0 = all)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    fmt = args.format
    prefix = "vqa_video_" if fmt == "video" else "vqa_"
    print(f"Output format: {fmt}")
    if fmt == "video":
        print(f"Train: multi-turn (1 sample per clip, ~14x faster tokenization)")
        print(f"Val:   single-turn (for correct Lingo-Judge evaluation)")
        print(f"System prompt: {SYSTEM_PROMPT}")

    # === Load training data ===
    train_dfs = []
    for category in ["action", "scenery"]:
        path = os.path.join(args.input_dir, category, "train.parquet")
        if os.path.exists(path):
            df = pd.read_parquet(path)
            df["_category"] = category
            train_dfs.append(df)
            print(f"Loaded {category}: {len(df):,} QA pairs, "
                  f"{df['segment_id'].nunique():,} segments")
        else:
            print(f"WARNING: {path} not found, skipping")

    if not train_dfs:
        print(f"ERROR: No training data found in {args.input_dir}")
        return

    train_df = pd.concat(train_dfs, ignore_index=True)
    total_qa = len(train_df)
    print(f"Total: {total_qa:,} QA pairs")

    if args.max_samples > 0 and total_qa > args.max_samples:
        train_df = train_df.sample(n=args.max_samples, random_state=args.seed)
        total_qa = len(train_df)
        print(f"Subsampled to {total_qa:,} QA pairs")

    # === Group QA pairs by clip (segment_id + category) ===
    clip_groups = defaultdict(list)
    skipped = 0
    for _, row in tqdm(train_df.iterrows(), total=total_qa, desc="Grouping by clip"):
        category = row["_category"]
        image_paths = get_image_paths(row, category)
        if image_paths is None:
            skipped += 1
            continue
        question = row.get("question", "")
        answer = row.get("answer", "")
        qid = row.get("question_id", "")
        clip_groups[(row["segment_id"], category)].append((question, answer, qid, image_paths))

    print(f"Grouped into {len(clip_groups):,} unique clips "
          f"(avg {(total_qa - skipped) / len(clip_groups):.1f} QA/clip)")
    if skipped:
        print(f"Skipped {skipped:,} samples (missing images)")

    # === Split clips into train/val (clip-level, no leakage) ===
    clip_keys = list(clip_groups.keys())
    random.shuffle(clip_keys)
    val_clip_count = int(len(clip_keys) * args.val_ratio)

    val_keys = set(clip_keys[:val_clip_count])
    train_groups = {k: v for k, v in clip_groups.items() if k not in val_keys}
    val_groups = {k: v for k, v in clip_groups.items() if k in val_keys}

    train_qa_count = sum(len(v) for v in train_groups.values())
    val_qa_count = sum(len(v) for v in val_groups.values())

    # === Build output samples ===
    if fmt == "video":
        # Train: multi-turn (each clip = 1 sample with all QA as turns)
        train_data = build_multiturn_from_groups(train_groups)
        # Val: single-turn (each QA = 1 sample, needed for Lingo-Judge eval)
        val_data = build_singleturn_from_groups(val_groups, fmt=fmt)
        random.shuffle(val_data)
    else:
        # Both train and val: single-turn
        train_data = build_singleturn_from_groups(train_groups, fmt=fmt)
        val_data = build_singleturn_from_groups(val_groups, fmt=fmt)
        random.shuffle(train_data)
        random.shuffle(val_data)

    # === Write output ===
    train_file = os.path.join(args.output_dir, f"{prefix}train.json")
    val_file = os.path.join(args.output_dir, f"{prefix}val.json")

    with open(train_file, "w") as f:
        json.dump(train_data, f, indent=2)
    with open(val_file, "w") as f:
        json.dump(val_data, f, indent=2)

    if fmt == "video":
        avg_turns = train_qa_count / len(train_data) if train_data else 0
        print(f"\nTraining split (clip-level, no leakage):")
        print(f"  Train: {len(train_data):,} clips ({train_qa_count:,} QA pairs, "
              f"multi-turn, {avg_turns:.1f} turns/clip) -> {train_file}")
        print(f"  Val:   {len(val_data):,} samples (single-turn) -> {val_file}")
        print(f"  Tokenization speedup: ~{train_qa_count // len(train_data)}x vs single-turn")
    else:
        print(f"\nTraining split:")
        print(f"  Train: {len(train_data):,} samples -> {train_file}")
        print(f"  Val:   {len(val_data):,} samples -> {val_file}")

    # === Process evaluation / test set (always single-turn) ===
    eval_path = os.path.join(args.input_dir, "evaluation", "val.parquet")
    if os.path.exists(eval_path):
        eval_df = pd.read_parquet(eval_path)
        print(f"\nLoaded evaluation: {len(eval_df):,} rows "
              f"({eval_df['question_id'].nunique()} unique questions, "
              f"{eval_df['segment_id'].nunique()} segments)")

        unique_questions = eval_df.drop_duplicates(subset=["question_id", "segment_id"])

        test_converted = []
        for _, row in tqdm(unique_questions.iterrows(), total=len(unique_questions),
                           desc="Converting test"):
            result = convert_test_sample(row, fmt=fmt)
            if result:
                test_converted.append(result)

        test_file = os.path.join(args.output_dir, f"{prefix}test.json")
        with open(test_file, "w") as f:
            json.dump(test_converted, f, indent=2)
        print(f"  Test:  {len(test_converted)} samples -> {test_file}")

        # Save references for LingoJudge evaluation
        refs = eval_df.groupby(["question_id", "segment_id", "question"]).agg(
            references=("answer", list)
        ).reset_index()

        refs_list = refs.to_dict(orient="records")
        refs_file = os.path.join(args.output_dir, f"{prefix}test_refs.json")
        with open(refs_file, "w") as f:
            json.dump(refs_list, f, indent=2)
        print(f"  Refs:  {len(refs_list)} questions with {eval_df.shape[0]} total refs -> {refs_file}")
    else:
        print(f"\nWARNING: Evaluation set not found at {eval_path}")

    # === Summary ===
    print(f"\nDone. Files in {args.output_dir}/")


if __name__ == "__main__":
    main()
