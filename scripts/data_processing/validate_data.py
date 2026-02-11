"""
Validate processed datasets for correctness before training.

Checks:
1. JSON format validity
2. Image paths exist
3. <image> placeholder count matches images list length
4. Bbox coordinates in valid range (for grounding)
5. Trajectory waypoint format (for trajectory)
6. Reports statistics per task

Usage:
    python scripts/data_processing/validate_data.py --data-dir data/processed
    python scripts/data_processing/validate_data.py --data-dir data/processed --check-images
"""

import argparse
import json
import os
import re
import sys


def validate_sample(sample, check_images=False, data_root="data"):
    """Validate a single sample. Returns list of error strings."""
    errors = []
    sample_id = sample.get("id", "unknown")

    # Check required fields
    if "conversations" not in sample:
        errors.append(f"[{sample_id}] Missing 'conversations' field")
        return errors
    if "images" not in sample:
        errors.append(f"[{sample_id}] Missing 'images' field")
        return errors

    convs = sample["conversations"]
    images = sample["images"]

    # Check conversation structure
    if len(convs) < 2:
        errors.append(f"[{sample_id}] Conversation has < 2 turns")
    for turn in convs:
        if "from" not in turn or "value" not in turn:
            errors.append(f"[{sample_id}] Conversation turn missing 'from' or 'value'")
        if turn.get("from") not in ("human", "gpt", "system"):
            errors.append(f"[{sample_id}] Invalid role: {turn.get('from')}")

    # Check image placeholder count matches
    user_text = " ".join(t["value"] for t in convs if t.get("from") == "human")
    placeholder_count = user_text.count("<image>")
    if placeholder_count != len(images):
        errors.append(
            f"[{sample_id}] Image mismatch: {placeholder_count} <image> placeholders "
            f"but {len(images)} image paths"
        )

    # Check image paths exist
    if check_images:
        for img_path in images:
            full_path = os.path.join(data_root, img_path)
            if not os.path.exists(full_path):
                errors.append(f"[{sample_id}] Image not found: {full_path}")

    # Task-specific validation
    if sample_id.startswith("talk2car"):
        # Validate grounding bbox
        gpt_text = " ".join(t["value"] for t in convs if t.get("from") == "gpt")
        bbox_match = re.findall(r"\((\d+),\s*(\d+)\)", gpt_text)
        if len(bbox_match) < 2:
            errors.append(f"[{sample_id}] Could not parse bbox coordinates")
        else:
            for x, y in bbox_match:
                if int(x) > 1000 or int(y) > 1000:
                    errors.append(
                        f"[{sample_id}] Bbox coordinate out of range: ({x}, {y})"
                    )

    elif sample_id.startswith("covla"):
        # Validate trajectory waypoints
        gpt_text = " ".join(t["value"] for t in convs if t.get("from") == "gpt")
        waypoint_matches = re.findall(r"t=[\d.]+s:\s*\(([-\d.]+),\s*([-\d.]+)\)", gpt_text)
        if len(waypoint_matches) == 0:
            errors.append(f"[{sample_id}] No trajectory waypoints found in output")
        for x, y in waypoint_matches:
            try:
                float(x)
                float(y)
            except ValueError:
                errors.append(f"[{sample_id}] Invalid waypoint: ({x}, {y})")

    return errors


def validate_file(filepath, check_images=False, data_root="data"):
    """Validate an entire processed JSON file."""
    print(f"\nValidating: {filepath}")

    if not os.path.exists(filepath):
        print(f"  FILE NOT FOUND")
        return {"file": filepath, "status": "not_found"}

    with open(filepath, "r") as f:
        data = json.load(f)

    total = len(data)
    all_errors = []
    task_counts = {"grounding": 0, "vqa": 0, "trajectory": 0, "other": 0}

    for sample in data:
        errors = validate_sample(sample, check_images, data_root)
        all_errors.extend(errors)

        sample_id = sample.get("id", "")
        if sample_id.startswith("talk2car"):
            task_counts["grounding"] += 1
        elif sample_id.startswith("lingoqa"):
            task_counts["vqa"] += 1
        elif sample_id.startswith("covla"):
            task_counts["trajectory"] += 1
        else:
            task_counts["other"] += 1

    # Report
    error_count = len(all_errors)
    status = "PASS" if error_count == 0 else "FAIL"

    print(f"  Status: {status}")
    print(f"  Total samples: {total:,}")
    print(f"  Task breakdown: {task_counts}")
    print(f"  Errors: {error_count}")

    if all_errors:
        print(f"  First 5 errors:")
        for err in all_errors[:5]:
            print(f"    - {err}")
        if len(all_errors) > 5:
            print(f"    ... and {len(all_errors) - 5} more")

    return {
        "file": filepath,
        "status": status,
        "total": total,
        "errors": error_count,
        "task_counts": task_counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate processed datasets")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--data-root", type=str, default="data",
                        help="Root directory for resolving image paths")
    parser.add_argument("--check-images", action="store_true",
                        help="Also check that image files exist on disk")
    args = parser.parse_args()

    # Find all JSON files in processed dir
    json_files = sorted([
        os.path.join(args.data_dir, f)
        for f in os.listdir(args.data_dir)
        if f.endswith(".json") and f != "dataset_info.json"
    ]) if os.path.exists(args.data_dir) else []

    if not json_files:
        print(f"No processed JSON files found in {args.data_dir}")
        print("Run the conversion scripts first:")
        print("  python scripts/data_processing/convert_talk2car.py")
        print("  python scripts/data_processing/convert_lingoqa.py")
        print("  python scripts/data_processing/convert_covla.py")
        print("  python scripts/data_processing/build_multitask.py")
        return

    print(f"Found {len(json_files)} files to validate")

    results = []
    for filepath in json_files:
        result = validate_file(filepath, args.check_images, args.data_root)
        results.append(result)

    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    total_samples = 0
    total_errors = 0
    all_pass = True

    for r in results:
        status_icon = "OK" if r["status"] == "PASS" else "FAIL" if r["status"] == "not_found" else "FAIL"
        if r["status"] != "PASS":
            all_pass = False
        total_samples += r.get("total", 0)
        total_errors += r.get("errors", 0)
        print(f"  [{status_icon}] {r['file']}: {r.get('total', 0):,} samples, {r.get('errors', 0)} errors")

    print(f"\nTotal: {total_samples:,} samples, {total_errors} errors")
    print(f"Overall: {'ALL PASSED' if all_pass else 'SOME FAILED'}")

    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
