"""
LingoQA Dataset for 3B training with full 5-frame video clips.

Key differences from original dataset_lingoqa.py:
1. Loads ALL 5 frames per clip (0.jpg - 4.jpg) as video
2. Supports video mode for Qwen2.5-VL temporal understanding
3. Includes Action dataset (265k samples) + Scenery dataset (148k samples)

Dataset statistics:
- Scenery: 3,508 clips, 148,506 QA pairs (~42.3 per clip)
- Action: 24,491 clips, 265,323 QA pairs (~10.8 per clip)
- Combined: ~28,000 clips, ~413,829 QA pairs
- Each clip has 5 frames at 1Hz (4 seconds of video)
"""

from __future__ import annotations
import csv
import os
from dataclasses import dataclass
from typing import List, Dict, Any, Optional


class LingoQADataset3B:
    """
    LingoQA dataset with 5-frame video clips for better temporal understanding.

    The paper shows that using 5 frames (4 seconds at 1Hz) significantly
    outperforms single-frame: 60.8% vs 57.0% for the model, and
    96.6% vs 81.8% for humans.
    """

    def __init__(
        self,
        index_csv: str,
        system_prompt: str = "You are a helpful driving assistant. Answer the question based on the video frames from the vehicle's front camera.",
        use_video: bool = True,
        num_frames: int = 5,
    ):
        """
        Args:
            index_csv: Path to train_index.csv
            system_prompt: System prompt for the model
            use_video: If True, load all 5 frames as video. If False, use single frame.
            num_frames: Number of frames to use (1-5)
        """
        self.rows = list(csv.DictReader(open(index_csv)))
        self.system_prompt = system_prompt
        self.use_video = use_video
        self.num_frames = min(num_frames, 5)

        # Build clip-to-frames mapping for efficiency
        self._build_frame_mapping()

    def _build_frame_mapping(self):
        """Pre-compute the frame paths for each clip."""
        self.clip_frames = {}

        for row in self.rows:
            image_path = row.get("image_path", "").strip()
            if not image_path:
                continue

            # Extract clip directory (parent of 0.jpg)
            clip_dir = os.path.dirname(image_path)

            if clip_dir not in self.clip_frames:
                # Generate all 5 frame paths
                frames = [os.path.join(clip_dir, f"{i}.jpg") for i in range(5)]
                # Verify they exist (first time only)
                if all(os.path.exists(f) for f in frames):
                    self.clip_frames[clip_dir] = frames
                else:
                    # Fallback to single frame
                    self.clip_frames[clip_dir] = [image_path]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]

        image_path = r.get("image_path", "").strip()
        if not image_path:
            # Fallback for eval data with video_path
            image_path = r.get("video_path", "").strip()

        clip_dir = os.path.dirname(image_path)
        frames = self.clip_frames.get(clip_dir, [image_path])

        # Select frames based on num_frames setting
        if self.use_video and len(frames) >= self.num_frames:
            # Use evenly spaced frames if num_frames < 5
            if self.num_frames == 5:
                selected_frames = frames
            elif self.num_frames == 3:
                selected_frames = [frames[0], frames[2], frames[4]]
            elif self.num_frames == 1:
                selected_frames = [frames[2]]  # Middle frame
            else:
                # Evenly space
                indices = [int(i * 4 / (self.num_frames - 1)) for i in range(self.num_frames)]
                selected_frames = [frames[idx] for idx in indices]

            # Video format for Qwen2.5-VL
            media = {"type": "video", "video": selected_frames, "fps": 1.0}
        else:
            # Single image mode
            media = {"type": "image", "image": image_path}

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}]
            },
            {
                "role": "user",
                "content": [
                    media,
                    {"type": "text", "text": r["question"]}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": r["answer"]}]
            },
        ]

        return {"messages": messages, "answer_text": r["answer"]}


class LingoQADatasetCombined3B:
    """
    Combined Scenery + Action dataset for full LingoQA training.

    Total: ~413,829 QA pairs from ~28,000 unique clips.
    - Scenery: 148,506 samples (3,508 clips) - perception-focused
    - Action: 265,323 samples (24,491 clips) - driving action-focused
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
        system_prompt: str = "You are a helpful driving assistant. Answer the question based on the video frames from the vehicle's front camera.",
        use_video: bool = True,
        include_action: bool = True,
    ):
        """
        Args:
            scenery_csv: Path to scenery train_index.csv
            action_parquet: Path to action train.parquet
            action_images_base: Base directory for action images
            system_prompt: System prompt for the model
            use_video: If True, load all 5 frames as video
            include_action: If True, include Action dataset
        """
        self.system_prompt = system_prompt
        self.use_video = use_video
        self.samples = []

        # Use defaults if not specified
        scenery_csv = scenery_csv or self.DEFAULT_SCENERY_CSV
        action_parquet = action_parquet or self.DEFAULT_ACTION_PARQUET
        action_images_base = action_images_base or self.DEFAULT_ACTION_IMAGES_BASE

        # Load Scenery dataset
        self._load_scenery(scenery_csv)

        # Load Action dataset if available and requested
        if include_action and os.path.exists(action_parquet):
            self._load_action(action_parquet, action_images_base)

        print(f"Combined dataset: {len(self.samples)} samples")

    def _load_scenery(self, csv_path: str):
        """Load Scenery dataset with 5 frames per clip."""
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))

        for row in rows:
            image_path = row.get("image_path", "").strip()
            if not image_path:
                continue

            clip_dir = os.path.dirname(image_path)
            frames = [os.path.join(clip_dir, f"{i}.jpg") for i in range(5)]

            # Verify frames exist
            if not all(os.path.exists(f) for f in frames):
                frames = [image_path]  # Fallback

            self.samples.append({
                "frames": frames,
                "question": row["question"],
                "answer": row["answer"],
                "source": "scenery"
            })

        print(f"Loaded {len(self.samples)} Scenery samples")

    def _load_action(self, parquet_path: str, images_base: str):
        """Load Action dataset with 5 frames per clip."""
        try:
            import pandas as pd
            df = pd.read_parquet(parquet_path)

            loaded = 0
            skipped = 0

            # Check first sample to verify images exist
            first_row = df.iloc[0]
            first_frames = [os.path.join(images_base, p) for p in first_row["images"]]
            if not os.path.exists(first_frames[0]):
                print(f"Action images not found at {images_base}")
                print(f"  Expected: {first_frames[0]}")
                print(f"  Please ensure Action dataset is extracted")
                return

            for _, row in df.iterrows():
                # Build frame paths
                frames = [os.path.join(images_base, p) for p in row["images"]]

                # Only verify first frame exists (for speed)
                if os.path.exists(frames[0]):
                    self.samples.append({
                        "frames": frames,
                        "question": row["question"],
                        "answer": row["answer"],
                        "source": "action"
                    })
                    loaded += 1
                else:
                    skipped += 1

            print(f"Loaded {loaded} Action samples (skipped {skipped})")

        except Exception as e:
            print(f"Could not load Action dataset: {e}")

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


# Convenience function
def create_dataset(
    index_csv: str = "/data/lingoqa/train_index.csv",
    use_video: bool = True,
    num_frames: int = 5,
) -> LingoQADataset3B:
    """Create the 3B dataset with video support."""
    return LingoQADataset3B(
        index_csv=index_csv,
        use_video=use_video,
        num_frames=num_frames,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--combined", action="store_true", help="Test combined dataset")
    args = parser.parse_args()

    if args.combined:
        # Test combined dataset
        print("Testing LingoQADatasetCombined3B...")
        print("=" * 60)

        ds = LingoQADatasetCombined3B(
            use_video=True,
            include_action=True,
        )

        print(f"\nDataset size: {len(ds)}")

        # Count by source
        scenery_count = sum(1 for s in ds.samples if s["source"] == "scenery")
        action_count = sum(1 for s in ds.samples if s["source"] == "action")
        print(f"  Scenery samples: {scenery_count}")
        print(f"  Action samples: {action_count}")

        # Test samples from each source
        for source in ["scenery", "action"]:
            idx = next((i for i, s in enumerate(ds.samples) if s["source"] == source), None)
            if idx is not None:
                sample = ds[idx]
                print(f"\n{source.upper()} sample:")
                print(f"  Question: {sample['messages'][1]['content'][1]['text'][:80]}...")
                media = sample['messages'][1]['content'][0]
                if media['type'] == 'video':
                    print(f"  Video: {len(media['video'])} frames")
                    print(f"  First: {media['video'][0]}")

    else:
        # Test Scenery-only dataset
        print("Testing LingoQADataset3B (Scenery only)...")
        print("=" * 60)

        ds = LingoQADataset3B(
            "/data/lingoqa/train_index.csv",
            use_video=True,
            num_frames=5,
        )

        print(f"Dataset size: {len(ds)}")

        sample = ds[0]
        print(f"\nSample 0:")
        print(f"  Question: {sample['messages'][1]['content'][1]['text'][:80]}...")
        print(f"  Answer: {sample['answer_text'][:80]}...")

        media = sample['messages'][1]['content'][0]
        print(f"  Media type: {media['type']}")
        if media['type'] == 'video':
            print(f"  Video frames: {len(media['video'])} frames")
            print(f"  First frame: {media['video'][0]}")
            print(f"  FPS: {media.get('fps', 'N/A')}")
        else:
            print(f"  Image: {media['image']}")
