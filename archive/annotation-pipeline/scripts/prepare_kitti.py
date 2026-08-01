"""Download KITTI 2D object detection dataset and convert labels to YOLO format.

Downloads:
  - Left color images (training): ~12GB
  - Training labels: ~5MB

After running, creates:
  data/kitti/images/   — image files
  data/kitti/labels_gt/ — ground truth YOLO format labels
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# KITTI class -> our pipeline class ID mapping
KITTI_CLASS_MAP = {
    "Car": 0,
    "Van": 0,       # merge Van into car
    "Truck": 1,
    "Pedestrian": 5,
    "Person_sitting": 5,
    "Cyclist": 4,
    "Tram": 2,      # map to bus (closest)
    # Ignored:
    "Misc": None,
    "DontCare": None,
}

BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "kitti"


def download_kitti():
    """Download KITTI training images and labels."""
    images_url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip"
    labels_url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip"

    download_dir = BASE_DIR / "downloads"
    download_dir.mkdir(parents=True, exist_ok=True)

    for name, url in [("images", images_url), ("labels", labels_url)]:
        zip_path = download_dir / f"{name}.zip"
        if zip_path.exists():
            print(f"  {name}.zip already downloaded, skipping")
            continue
        print(f"  Downloading {name} from {url}...")
        subprocess.run(["wget", "-q", "--show-progress", "-O", str(zip_path), url], check=True)

    return download_dir


def extract_kitti(download_dir: Path):
    """Extract KITTI zips and organize into images/ and labels_kitti/."""
    images_dir = BASE_DIR / "images"
    labels_kitti_dir = BASE_DIR / "labels_kitti"

    # Extract images
    if not images_dir.exists() or len(list(images_dir.glob("*.png"))) == 0:
        print("  Extracting images...")
        images_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(download_dir / "images.zip") as z:
            z.extractall(download_dir / "extracted_images")
        # Move from nested structure: training/image_2/*.png -> images/
        src = download_dir / "extracted_images" / "training" / "image_2"
        for f in sorted(src.glob("*.png")):
            shutil.move(str(f), str(images_dir / f.name))
        shutil.rmtree(download_dir / "extracted_images", ignore_errors=True)
        print(f"  {len(list(images_dir.glob('*.png')))} images extracted")
    else:
        print(f"  Images already extracted ({len(list(images_dir.glob('*.png')))} files)")

    # Extract labels
    if not labels_kitti_dir.exists() or len(list(labels_kitti_dir.glob("*.txt"))) == 0:
        print("  Extracting labels...")
        labels_kitti_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(download_dir / "labels.zip") as z:
            z.extractall(download_dir / "extracted_labels")
        src = download_dir / "extracted_labels" / "training" / "label_2"
        for f in sorted(src.glob("*.txt")):
            shutil.move(str(f), str(labels_kitti_dir / f.name))
        shutil.rmtree(download_dir / "extracted_labels", ignore_errors=True)
        print(f"  {len(list(labels_kitti_dir.glob('*.txt')))} labels extracted")
    else:
        print(f"  Labels already extracted ({len(list(labels_kitti_dir.glob('*.txt')))} files)")

    return images_dir, labels_kitti_dir


def convert_kitti_to_yolo(labels_kitti_dir: Path, images_dir: Path):
    """Convert KITTI label format to YOLO format.

    KITTI format per line:
      type truncated occluded alpha x1 y1 x2 y2 h w l x y z ry

    YOLO format per line:
      class_id cx cy w h  (all normalized 0-1)
    """
    from PIL import Image

    labels_gt_dir = BASE_DIR / "labels_gt"
    labels_gt_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    total_boxes = 0
    skipped_classes = set()

    for kitti_label in sorted(labels_kitti_dir.glob("*.txt")):
        stem = kitti_label.stem
        img_path = images_dir / f"{stem}.png"
        if not img_path.exists():
            continue

        img = Image.open(img_path)
        img_w, img_h = img.size

        yolo_lines = []
        for line in kitti_label.read_text().strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split()
            kitti_class = parts[0]

            cls_id = KITTI_CLASS_MAP.get(kitti_class)
            if cls_id is None:
                skipped_classes.add(kitti_class)
                continue

            # KITTI bbox: x1, y1, x2, y2 (pixels)
            x1 = float(parts[4])
            y1 = float(parts[5])
            x2 = float(parts[6])
            y2 = float(parts[7])

            # Convert to YOLO normalized cxcywh
            cx = ((x1 + x2) / 2) / img_w
            cy = ((y1 + y2) / 2) / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h

            # Clip to [0, 1]
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            w = max(0, min(1, w))
            h = max(0, min(1, h))

            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            total_boxes += 1

        (labels_gt_dir / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n" if yolo_lines else "")
        converted += 1

    print(f"  Converted {converted} label files ({total_boxes} boxes)")
    if skipped_classes:
        print(f"  Skipped KITTI classes: {skipped_classes}")

    return labels_gt_dir


def create_subset(n: int = 200):
    """Create a small subset for quick testing."""
    images_dir = BASE_DIR / "images"
    labels_gt_dir = BASE_DIR / "labels_gt"
    sub_images = BASE_DIR / "images_subset"
    sub_labels = BASE_DIR / "labels_gt_subset"

    sub_images.mkdir(parents=True, exist_ok=True)
    sub_labels.mkdir(parents=True, exist_ok=True)

    all_images = sorted(images_dir.glob("*.png"))[:n]
    for img in all_images:
        dst_img = sub_images / img.name
        dst_lbl = sub_labels / (img.stem + ".txt")
        src_lbl = labels_gt_dir / (img.stem + ".txt")
        if not dst_img.exists():
            os.symlink(img, dst_img)
        if src_lbl.exists() and not dst_lbl.exists():
            os.symlink(src_lbl, dst_lbl)

    print(f"  Subset created: {len(all_images)} images in {sub_images}")
    return sub_images, sub_labels


def main():
    print("=== KITTI Dataset Preparation ===\n")

    print("Step 1: Download KITTI")
    download_dir = download_kitti()

    print("\nStep 2: Extract")
    images_dir, labels_kitti_dir = extract_kitti(download_dir)

    print("\nStep 3: Convert KITTI labels to YOLO format")
    labels_gt_dir = convert_kitti_to_yolo(labels_kitti_dir, images_dir)

    print("\nStep 4: Create 200-image subset for quick testing")
    sub_img, sub_lbl = create_subset(200)

    print("\n=== Done! ===")
    print(f"Full dataset:  {images_dir}")
    print(f"Ground truth:  {labels_gt_dir}")
    print(f"Subset images: {sub_img}")
    print(f"Subset labels: {sub_lbl}")
    print(f"\nRun benchmark: python benchmark.py --images {sub_img} --gt-labels {sub_lbl}")


if __name__ == "__main__":
    main()
