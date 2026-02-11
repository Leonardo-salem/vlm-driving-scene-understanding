"""
Download LingoQA images on the remote VM.

The parquet files (QA pairs) have already been downloaded and converted.
This script downloads only the images.zip archives from Google Drive and extracts them.

Total sizes (approximate):
    action:     ~19 GB (24.5K video segments, 5 frames each)
    scenery:    ~8 GB (3.5K video segments, 5 frames each)
    evaluation: ~200 MB (100 video segments, 5 frames each)

After extraction, images are at:
    data/raw/lingoqa/{category}/images/{split}/{segment_id}/{0-4}.jpg

Requirements:
    pip install gdown

Usage:
    python scripts/data_processing/download_lingoqa_images.py
    python scripts/data_processing/download_lingoqa_images.py --subsets evaluation  # test only
    python scripts/data_processing/download_lingoqa_images.py --subsets evaluation scenery
"""

import argparse
import os
import zipfile

try:
    import gdown
except ImportError:
    print("gdown is required: pip install gdown")
    raise

# Google Drive file IDs for images.zip in each subset
IMAGE_FILES = {
    "action": {
        "file_id": "1Iqps7_irlTcVAXPeujJKLaw9QRdY0U7o",
        "output_dir": "data/raw/lingoqa/action",
    },
    "scenery": {
        "file_id": "1Qv04SMKRMWW0sAGRTNCrXIDPbRaZWFrR",
        "output_dir": "data/raw/lingoqa/scenery",
    },
    "evaluation": {
        "file_id": "1U5tBTZjw0rH9ID1JuuWsOmIp2HNvQvQo",
        "output_dir": "data/raw/lingoqa/evaluation",
    },
}


def main():
    parser = argparse.ArgumentParser(description="Download LingoQA images")
    parser.add_argument("--subsets", nargs="+",
                        default=["evaluation", "scenery", "action"],
                        choices=["evaluation", "scenery", "action"],
                        help="Which subsets to download (default: all)")
    args = parser.parse_args()

    for subset in args.subsets:
        info = IMAGE_FILES[subset]
        output_dir = info["output_dir"]
        images_dir = os.path.join(output_dir, "images")
        zip_path = os.path.join(output_dir, "images.zip")

        # Check if already extracted
        if os.path.exists(images_dir) and len(os.listdir(images_dir)) > 0:
            n_dirs = sum(1 for d in os.listdir(images_dir)
                        if os.path.isdir(os.path.join(images_dir, d)))
            # images/ contains a split subfolder (train/ or val/)
            print(f"[{subset}] Already extracted ({n_dirs} subdirs in {images_dir}), skipping")
            continue

        os.makedirs(output_dir, exist_ok=True)

        print(f"[{subset}] Downloading images.zip...")
        url = f"https://drive.google.com/uc?id={info['file_id']}"
        gdown.download(url, zip_path, quiet=False)

        if not os.path.exists(zip_path):
            print(f"[{subset}] FAILED: download did not produce {zip_path}")
            continue

        print(f"[{subset}] Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)

        # Count extracted images
        n_images = 0
        for root, dirs, files in os.walk(images_dir):
            n_images += len([f for f in files if f.endswith(".jpg")])

        print(f"[{subset}] Done: {n_images} images extracted")

        # Remove zip to save space
        os.remove(zip_path)
        print(f"[{subset}] Removed {zip_path}")

    print("\nAll done!")


if __name__ == "__main__":
    main()
