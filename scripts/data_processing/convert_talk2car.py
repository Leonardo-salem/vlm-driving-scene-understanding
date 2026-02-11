"""
Convert Talk2Car Slim dataset to LLaMA-Factory ShareGPT format for visual grounding.

Talk2Car Slim format (per split JSON):
    {
      "commands": [
        {
          "command": "turn left to pick up the pedestrian",
          "2d_box": [x0, y0, w, h],    # pixel coordinates
          "t2c_img": "img_train_0.jpg", # image filename
          "command_token": "...",
          "obj_name": "human.pedestrian.adult",
          ...
        },
        ...
      ],
      "scene_tokens": [...]
    }

Output format (ShareGPT):
    [{id, conversations: [{from, value}], images: [path]}]

Usage:
    python scripts/data_processing/convert_talk2car.py \
        --input-dir data/raw/talk2car/repo/data/commands \
        --output-dir data/processed \
        --image-dir data/raw/talk2car/images
"""

import argparse
import json
import os

from tqdm import tqdm

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


def normalize_bbox(bbox_xywh, img_width, img_height, target_range=1000):
    """Normalize bbox [x0, y0, w, h] to (x1, y1), (x2, y2) in [0, target_range].

    Qwen2.5-VL uses [0, 1000] normalized coordinates for grounding.
    """
    x0, y0, w, h = bbox_xywh
    x1_norm = round(x0 / img_width * target_range)
    y1_norm = round(y0 / img_height * target_range)
    x2_norm = round((x0 + w) / img_width * target_range)
    y2_norm = round((y0 + h) / img_height * target_range)

    # Clamp to valid range
    x1_norm = max(0, min(target_range, x1_norm))
    y1_norm = max(0, min(target_range, y1_norm))
    x2_norm = max(0, min(target_range, x2_norm))
    y2_norm = max(0, min(target_range, y2_norm))

    return x1_norm, y1_norm, x2_norm, y2_norm


def get_image_size(image_path, cache):
    """Get image dimensions, with caching. Falls back to nuScenes default."""
    if image_path in cache:
        return cache[image_path]

    if PIL_AVAILABLE and os.path.exists(image_path):
        with Image.open(image_path) as img:
            size = img.size  # (width, height)
        cache[image_path] = size
        return size

    # Default nuScenes front camera resolution
    return (1600, 900)


def convert_split(commands, split_name, image_dir, image_sizes_cache):
    """Convert a list of Talk2Car commands to ShareGPT format.

    Args:
        commands: list of command dicts from Talk2Car JSON
        split_name: "train", "val", or "test"
        image_dir: directory containing the Talk2Car Slim images
        image_sizes_cache: dict for caching image dimensions

    Returns:
        (converted_list, skipped_count)
    """
    converted = []
    skipped = 0

    for idx, cmd in enumerate(tqdm(commands, desc=f"Converting {split_name}")):
        command_text = cmd.get("command", "")
        bbox = cmd.get("2d_box", None)
        image_name = cmd.get("t2c_img", "")
        command_token = cmd.get("command_token", f"{split_name}_{idx}")

        if not command_text or bbox is None or not image_name:
            skipped += 1
            continue

        # Resolve image path
        rel_image_path = os.path.join("raw/talk2car/images", image_name)
        full_image_path = os.path.join(image_dir, image_name)

        # Get image dimensions for normalization
        img_w, img_h = get_image_size(full_image_path, image_sizes_cache)

        # Normalize bbox from [x0, y0, w, h] to [0, 1000] (x1, y1), (x2, y2)
        x1, y1, x2, y2 = normalize_bbox(bbox, img_w, img_h)

        # Build ShareGPT conversation
        user_prompt = (
            f"<image>\n"
            f"[GROUNDING] Locate the following object in the driving scene: "
            f"{command_text}"
        )
        assistant_response = (
            f"The referred object is located at bbox: "
            f"({x1}, {y1}), ({x2}, {y2})"
        )

        sample = {
            "id": f"talk2car_{command_token}",
            "conversations": [
                {"from": "human", "value": user_prompt},
                {"from": "gpt", "value": assistant_response},
            ],
            "images": [rel_image_path],
        }
        converted.append(sample)

    return converted, skipped


def main():
    parser = argparse.ArgumentParser(description="Convert Talk2Car Slim to ShareGPT format")
    parser.add_argument("--input-dir", type=str,
                        default="data/raw/talk2car/repo/data/commands",
                        help="Path to Talk2Car commands directory")
    parser.add_argument("--output-dir", type=str, default="data/processed",
                        help="Output directory for processed data")
    parser.add_argument("--image-dir", type=str,
                        default="data/raw/talk2car/images",
                        help="Path to Talk2Car Slim images")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load split files
    split_files = {
        "train": os.path.join(args.input_dir, "train_commands.json"),
        "val": os.path.join(args.input_dir, "val_commands.json"),
        "test": os.path.join(args.input_dir, "test_commands.json"),
    }

    image_sizes_cache = {}
    total_converted = 0
    total_skipped = 0

    for split_name, filepath in split_files.items():
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping {split_name} split")
            continue

        print(f"\nLoading {split_name}: {filepath}")
        with open(filepath, "r") as f:
            data = json.load(f)

        commands = data.get("commands", [])
        print(f"  Found {len(commands)} commands")

        converted, skipped = convert_split(
            commands, split_name, args.image_dir, image_sizes_cache
        )
        total_converted += len(converted)
        total_skipped += skipped

        # Save output
        output_file = os.path.join(args.output_dir, f"grounding_{split_name}.json")
        with open(output_file, "w") as f:
            json.dump(converted, f, indent=2)

        print(f"  {len(converted)} converted → {output_file}")
        if skipped:
            print(f"  {skipped} skipped (missing data)")

    print(f"\nTotal: {total_converted} converted, {total_skipped} skipped")

    if not PIL_AVAILABLE:
        print("\nNOTE: PIL not installed — used default 1600x900 resolution for bbox normalization.")
        print("  Install Pillow for accurate normalization: pip install Pillow")


if __name__ == "__main__":
    main()
