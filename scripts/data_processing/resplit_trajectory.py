#!/usr/bin/env python3
"""Re-split trajectory data at scene level to fix data leakage.

The original convert_covla.py splits at frame level — adjacent frames from the
same driving clip can appear in both train and val. This inflates metrics.

This script:
1. Loads existing trajectory_train.json + trajectory_val.json
2. Merges all samples
3. Extracts scene ID from image path
4. Splits at scene level (40 train / 10 val out of 50 scenes)
5. Saves new train/val JSONs (overwrites originals)

Usage:
    python scripts/resplit_trajectory.py \
        --data_dir data/processed \
        --val_scenes 10
"""

import argparse
import json
import logging
import random
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def extract_scene_id(sample):
    """Extract scene ID from image path.

    Image paths look like: raw/covla/images/2022-12-19--12-54-00--106_first/0313.png
    Scene ID is the directory name: 2022-12-19--12-54-00--106_first
    """
    image_path = sample["images"][0]
    parts = image_path.split("/")
    # Expected: raw/covla/images/<scene_id>/<frame>.png
    if len(parts) >= 4:
        return parts[3]  # index 3 = scene_id
    return None


def main():
    parser = argparse.ArgumentParser(description="Re-split trajectory data at scene level")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--val_scenes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true",
                        help="Print stats without saving")
    args = parser.parse_args()

    train_path = f"{args.data_dir}/trajectory_train.json"
    val_path = f"{args.data_dir}/trajectory_val.json"

    # Load and merge
    logger.info(f"Loading {train_path}...")
    with open(train_path) as f:
        train_data = json.load(f)
    logger.info(f"Loading {val_path}...")
    with open(val_path) as f:
        val_data = json.load(f)

    all_data = train_data + val_data
    logger.info(f"Total samples: {len(all_data)} ({len(train_data)} train + {len(val_data)} val)")

    # Group by scene
    scene_groups = defaultdict(list)
    no_scene = 0
    for sample in all_data:
        scene_id = extract_scene_id(sample)
        if scene_id:
            scene_groups[scene_id].append(sample)
        else:
            no_scene += 1
            logger.warning(f"Could not extract scene from: {sample['images'][0]}")

    scenes = sorted(scene_groups.keys())
    logger.info(f"Found {len(scenes)} scenes, {no_scene} samples without scene ID")

    # Print scene stats
    scene_counts = [(s, len(scene_groups[s])) for s in scenes]
    for s, c in scene_counts:
        logger.info(f"  {s}: {c} samples")

    # Check current overlap
    train_scenes = set()
    for sample in train_data:
        sid = extract_scene_id(sample)
        if sid:
            train_scenes.add(sid)
    val_scenes = set()
    for sample in val_data:
        sid = extract_scene_id(sample)
        if sid:
            val_scenes.add(sid)
    overlap = train_scenes & val_scenes
    logger.info(f"Current overlap: {len(overlap)} scenes in both train and val")

    # Split at scene level
    random.seed(args.seed)
    shuffled_scenes = list(scenes)
    random.shuffle(shuffled_scenes)

    val_scene_set = set(shuffled_scenes[:args.val_scenes])
    train_scene_set = set(shuffled_scenes[args.val_scenes:])

    new_train = []
    new_val = []
    for scene_id in scenes:
        if scene_id in val_scene_set:
            new_val.extend(scene_groups[scene_id])
        else:
            new_train.extend(scene_groups[scene_id])

    # Shuffle within splits
    random.shuffle(new_train)
    random.shuffle(new_val)

    logger.info(f"\nNew split:")
    logger.info(f"  Train: {len(new_train)} samples from {len(train_scene_set)} scenes")
    logger.info(f"  Val:   {len(new_val)} samples from {len(val_scene_set)} scenes")
    logger.info(f"  Val scenes: {sorted(val_scene_set)}")

    # Verify no overlap
    new_train_scenes = set(extract_scene_id(s) for s in new_train)
    new_val_scenes = set(extract_scene_id(s) for s in new_val)
    new_overlap = new_train_scenes & new_val_scenes
    assert len(new_overlap) == 0, f"Data leakage! Overlap: {new_overlap}"
    logger.info("  No scene overlap — data leakage FIXED")

    if args.dry_run:
        logger.info("Dry run — not saving")
        return

    # Save (overwrite originals)
    logger.info(f"Saving {train_path}...")
    with open(train_path, "w") as f:
        json.dump(new_train, f, indent=2)

    logger.info(f"Saving {val_path}...")
    with open(val_path, "w") as f:
        json.dump(new_val, f, indent=2)

    logger.info("Done!")


if __name__ == "__main__":
    main()
