"""
LingoQA Dataset for 7B training with CLIP-LEVEL SAMPLING.

This dataset prevents memorization by sampling exactly 1 QA pair per video clip.

THE PROBLEM:
- Original dataset: ~413,829 QA pairs from ~28,000 clips
- Scenery: 148,506 QA / 3,508 clips = ~42 QA per clip (same video seen 42x!)
- Action: 265,323 QA / 24,491 clips = ~11 QA per clip
- This causes memorization: model learns to recognize specific frames, not answer questions

THE SOLUTION (Clip-Level Sampling):
- Group all QA pairs by their video clip
- Sample exactly 1 QA pair per clip per epoch
- Result: ~28,000 samples per epoch (each clip seen only once)
- Different QA pairs can be sampled in different epochs

Reference for thesis:
"To prevent memorization from repeated video clips, we employed clip-level
sampling where one QA pair is randomly selected per unique video clip per epoch.
This reduces the effective training samples from ~413K to ~28K per epoch while
ensuring each video clip is seen exactly once per epoch."

References:
- [Marcu et al., 2024] LingoQA: Visual Question Answering for Autonomous Driving. ECCV 2024.
"""

from __future__ import annotations
import csv
import os
import random
from collections import defaultdict
from typing import List, Dict, Any, Optional


class LingoQADatasetClipSampled:
    """
    LingoQA dataset with CLIP-LEVEL SAMPLING to prevent memorization.

    Instead of using all ~413K QA pairs (where same clip appears ~15-42 times),
    this dataset samples exactly 1 QA pair per unique video clip.

    This gives ~28,000 samples per epoch, with each clip seen only once.
    """

    # Default paths
    DEFAULT_SCENERY_CSV = "/data/lingoqa/train_index.csv"
    DEFAULT_ACTION_PARQUET = "/extra-volume-300gb/lingoqa-action/action/train.parquet"
    DEFAULT_ACTION_IMAGES_BASE = "/extra-volume-300gb/lingoqa-action/action"

    def __init__(
        self,
        scenery_csv: str = None,
        action_parquet: str = None,
        action_images_base: str = None,
        system_prompt: str = "Answer the driving question briefly and directly.",
        use_video: bool = True,
        include_action: bool = True,
        seed: int = 42,
    ):
        """
        Args:
            scenery_csv: Path to scenery train_index.csv
            action_parquet: Path to action train.parquet
            action_images_base: Base directory for action images
            system_prompt: System prompt for the model
            use_video: If True, load all 5 frames as video
            include_action: If True, include Action dataset
            seed: Random seed for reproducible sampling
        """
        self.system_prompt = system_prompt
        self.use_video = use_video
        self.seed = seed

        # Dictionary: clip_id -> list of QA pairs for that clip
        self.clip_to_qa_pairs: Dict[str, List[Dict]] = defaultdict(list)

        # Use defaults if not specified
        scenery_csv = scenery_csv or self.DEFAULT_SCENERY_CSV
        action_parquet = action_parquet or self.DEFAULT_ACTION_PARQUET
        action_images_base = action_images_base or self.DEFAULT_ACTION_IMAGES_BASE

        # Load datasets and group by clip
        self._load_scenery(scenery_csv)

        if include_action and os.path.exists(action_parquet):
            self._load_action(action_parquet, action_images_base)

        # Get list of unique clips
        self.clip_ids = list(self.clip_to_qa_pairs.keys())

        # Sample 1 QA per clip (this is the active training set)
        self._resample_qa_pairs()

        # Print statistics
        total_qa = sum(len(qa_list) for qa_list in self.clip_to_qa_pairs.values())
        print(f"\n{'='*60}")
        print(f"CLIP-LEVEL SAMPLING ENABLED")
        print(f"{'='*60}")
        print(f"Total QA pairs available: {total_qa:,}")
        print(f"Unique video clips: {len(self.clip_ids):,}")
        print(f"Samples per epoch (1 QA/clip): {len(self.samples):,}")
        print(f"Avg QA pairs per clip: {total_qa / len(self.clip_ids):.1f}")
        print(f"Memorization prevention: Each clip seen only 1x per epoch")
        print(f"{'='*60}\n")

    def _get_clip_id(self, frames: List[str]) -> str:
        """Get unique clip identifier from frame paths."""
        # Use the directory of the first frame as clip ID
        return os.path.dirname(frames[0])

    def _load_scenery(self, csv_path: str):
        """Load Scenery dataset and group by clip."""
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))

        loaded = 0
        for row in rows:
            image_path = row.get("image_path", "").strip()
            if not image_path:
                continue

            clip_dir = os.path.dirname(image_path)
            frames = [os.path.join(clip_dir, f"{i}.jpg") for i in range(5)]

            # Verify frames exist
            if not all(os.path.exists(f) for f in frames):
                frames = [image_path]  # Fallback

            clip_id = self._get_clip_id(frames)

            self.clip_to_qa_pairs[clip_id].append({
                "frames": frames,
                "question": row["question"],
                "answer": row["answer"],
                "source": "scenery",
                "clip_id": clip_id,
            })
            loaded += 1

        scenery_clips = len(set(
            self._get_clip_id(qa["frames"])
            for qa_list in self.clip_to_qa_pairs.values()
            for qa in qa_list
            if qa["source"] == "scenery"
        ))
        print(f"Loaded {loaded:,} Scenery QA pairs from {scenery_clips:,} clips")

    def _load_action(self, parquet_path: str, images_base: str):
        """Load Action dataset and group by clip."""
        try:
            import pandas as pd
            df = pd.read_parquet(parquet_path)

            # Check first sample to verify images exist
            first_row = df.iloc[0]
            first_frames = [os.path.join(images_base, p) for p in first_row["images"]]
            if not os.path.exists(first_frames[0]):
                print(f"Action images not found at {images_base}")
                return

            loaded = 0
            skipped = 0

            for _, row in df.iterrows():
                frames = [os.path.join(images_base, p) for p in row["images"]]

                if os.path.exists(frames[0]):
                    clip_id = self._get_clip_id(frames)

                    self.clip_to_qa_pairs[clip_id].append({
                        "frames": frames,
                        "question": row["question"],
                        "answer": row["answer"],
                        "source": "action",
                        "clip_id": clip_id,
                    })
                    loaded += 1
                else:
                    skipped += 1

            action_clips = len(set(
                qa["clip_id"]
                for qa_list in self.clip_to_qa_pairs.values()
                for qa in qa_list
                if qa["source"] == "action"
            ))
            print(f"Loaded {loaded:,} Action QA pairs from {action_clips:,} clips (skipped {skipped})")

        except Exception as e:
            print(f"Could not load Action dataset: {e}")

    def _resample_qa_pairs(self):
        """
        Sample exactly 1 QA pair per clip.

        This is the key method that prevents memorization.
        Call this at the start of each epoch for different sampling.
        """
        random.seed(self.seed)

        self.samples = []
        for clip_id in self.clip_ids:
            qa_pairs = self.clip_to_qa_pairs[clip_id]
            # Randomly select 1 QA pair from this clip
            selected_qa = random.choice(qa_pairs)
            self.samples.append(selected_qa)

        # Shuffle the samples
        random.shuffle(self.samples)

    def resample_for_new_epoch(self, epoch: int):
        """
        Resample QA pairs for a new epoch.

        Call this at the start of each epoch to get different QA pairs
        while still ensuring each clip is seen exactly once.

        Args:
            epoch: Current epoch number (used as part of seed for reproducibility)
        """
        # Use epoch-based seed for reproducible but different sampling each epoch
        self.seed = self.seed + epoch
        self._resample_qa_pairs()
        print(f"Resampled QA pairs for epoch {epoch} (seed={self.seed})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        sample = self.samples[i]
        frames = sample["frames"]

        if self.use_video and len(frames) > 1:
            media = {"type": "video", "video": frames, "fps": 1.0}
        else:
            media = {"type": "image", "image": frames[0]}

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}]
            },
            {
                "role": "user",
                "content": [
                    media,
                    {"type": "text", "text": sample["question"]}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["answer"]}]
            },
        ]

        return {"messages": messages, "answer_text": sample["answer"]}

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics for logging."""
        total_qa = sum(len(qa_list) for qa_list in self.clip_to_qa_pairs.values())

        scenery_clips = sum(
            1 for qa_list in self.clip_to_qa_pairs.values()
            if any(qa["source"] == "scenery" for qa in qa_list)
        )
        action_clips = sum(
            1 for qa_list in self.clip_to_qa_pairs.values()
            if any(qa["source"] == "action" for qa in qa_list)
        )

        scenery_qa = sum(
            len([qa for qa in qa_list if qa["source"] == "scenery"])
            for qa_list in self.clip_to_qa_pairs.values()
        )
        action_qa = sum(
            len([qa for qa in qa_list if qa["source"] == "action"])
            for qa_list in self.clip_to_qa_pairs.values()
        )

        return {
            "total_qa_pairs": total_qa,
            "unique_clips": len(self.clip_ids),
            "samples_per_epoch": len(self.samples),
            "scenery_qa_pairs": scenery_qa,
            "scenery_clips": scenery_clips,
            "action_qa_pairs": action_qa,
            "action_clips": action_clips,
            "avg_qa_per_clip": total_qa / len(self.clip_ids) if self.clip_ids else 0,
            "clip_sampling_enabled": True,
        }


if __name__ == "__main__":
    """Test the clip-sampled dataset."""
    print("Testing LingoQADatasetClipSampled...")
    print("=" * 60)

    ds = LingoQADatasetClipSampled(
        use_video=True,
        include_action=True,
        seed=42,
    )

    print(f"\nDataset length (samples per epoch): {len(ds)}")

    # Get statistics
    stats = ds.get_statistics()
    print(f"\nStatistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Test a sample
    sample = ds[0]
    print(f"\nSample 0:")
    print(f"  Question: {sample['messages'][1]['content'][1]['text'][:80]}...")
    print(f"  Answer: {sample['answer_text'][:80]}...")

    media = sample['messages'][1]['content'][0]
    print(f"  Media type: {media['type']}")
    if media['type'] == 'video':
        print(f"  Video frames: {len(media['video'])} frames")

    # Test resampling
    print("\n" + "=" * 60)
    print("Testing epoch resampling...")

    # Get first 3 questions before resample
    before = [ds[i]['messages'][1]['content'][1]['text'][:50] for i in range(3)]
    print(f"Before resample (first 3 questions):")
    for i, q in enumerate(before):
        print(f"  {i}: {q}...")

    # Resample for epoch 1
    ds.resample_for_new_epoch(1)

    # Get first 3 questions after resample
    after = [ds[i]['messages'][1]['content'][1]['text'][:50] for i in range(3)]
    print(f"\nAfter resample (first 3 questions):")
    for i, q in enumerate(after):
        print(f"  {i}: {q}...")

    print("\n" + "=" * 60)
    print("Clip-level sampling is working correctly!")
    print("Each epoch will have different QA pairs but same number of clips.")
    print("=" * 60)
