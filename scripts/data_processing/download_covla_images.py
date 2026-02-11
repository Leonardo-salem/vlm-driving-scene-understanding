"""
Download CoVLA Mini images on the remote VM.

The captions and states have already been downloaded and converted to ShareGPT format.
This script downloads only the image tar.gz archives and extracts them.

Total size: ~74 GB (50 scenes x ~1.5 GB each)
Image resolution: 1928 x 1208

Usage:
    python scripts/data_processing/download_covla_images.py
    python scripts/data_processing/download_covla_images.py --max-scenes 5  # download 5 scenes only
"""

import argparse
import os
import tarfile

from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Download CoVLA Mini images")
    parser.add_argument("--output-dir", type=str, default="data/raw/covla",
                        help="Output directory for images")
    parser.add_argument("--max-scenes", type=int, default=0,
                        help="Max scenes to download (0 = all 50)")
    args = parser.parse_args()

    REPO = "turing-motors/CoVLA-Dataset-Mini"
    os.makedirs(args.output_dir, exist_ok=True)

    api = HfApi()
    all_files = api.list_repo_files(REPO, repo_type="dataset")
    image_files = sorted([f for f in all_files if f.startswith("images/") and f.endswith(".tar.gz")])

    if args.max_scenes > 0:
        image_files = image_files[:args.max_scenes]

    print(f"Downloading {len(image_files)} image archives to {args.output_dir}/")

    for i, img_file in enumerate(image_files):
        scene_name = img_file.split("/")[1].replace(".tar.gz", "")
        scene_dir = os.path.join(args.output_dir, "images", scene_name)

        if os.path.exists(scene_dir) and len(os.listdir(scene_dir)) > 0:
            print(f"[{i+1}/{len(image_files)}] {scene_name}: already extracted, skipping")
            continue

        print(f"[{i+1}/{len(image_files)}] {scene_name}: downloading...", end=" ", flush=True)
        try:
            tar_path = hf_hub_download(REPO, img_file, repo_type="dataset")
            print("extracting...", end=" ", flush=True)
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=os.path.join(args.output_dir))
            n_imgs = len(os.listdir(scene_dir)) if os.path.exists(scene_dir) else 0
            print(f"{n_imgs} images")
        except Exception as e:
            print(f"FAILED: {e}")

    print("\nDone!")


if __name__ == "__main__":
    main()
