"""
Benchmark: Compare annotation quality across pipeline configurations on KITTI.

Runs GroundingDINO in multiple modes and evaluates each against KITTI ground truth.

Usage:
  # First prepare KITTI:
  python scripts/prepare_kitti.py

  # Then run benchmark (uses 200-image subset by default):
  python benchmark.py

  # Or specify custom paths:
  python benchmark.py --images data/kitti/images_subset --gt-labels data/kitti/labels_gt_subset

  # Skip specific modes:
  python benchmark.py --skip-sam --skip-sahi
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from evaluate import evaluate


def run_mode(mode_name: str, cmd_args: list[str], output_dir: str):
    """Run annotate.py with given args and return elapsed time."""
    print(f"\n{'=' * 60}")
    print(f"  Running: {mode_name}")
    print(f"  Output:  {output_dir}")
    print(f"{'=' * 60}\n")

    # Import and run directly to avoid subprocess overhead
    sys.argv = ["annotate.py"] + cmd_args
    start = time.time()

    # Reset module to re-parse args
    import importlib
    import annotate
    importlib.reload(annotate)
    annotate.main()

    elapsed = time.time() - start
    print(f"\n  {mode_name} completed in {elapsed:.1f}s")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description="Benchmark annotation pipeline on KITTI")
    parser.add_argument(
        "--images",
        default="data/kitti/images_subset",
        help="Image directory (default: 200-image KITTI subset)",
    )
    parser.add_argument(
        "--gt-labels",
        default="data/kitti/labels_gt_subset",
        help="Ground truth YOLO labels directory",
    )
    parser.add_argument("--config", default="config.yaml", help="Pipeline config file")
    parser.add_argument("--output-dir", default="benchmark_results", help="Base output directory")
    parser.add_argument("--skip-sam", action="store_true", help="Skip SAM 2 refinement mode")
    parser.add_argument("--skip-sahi", action="store_true", help="Skip SAHI mode")
    args = parser.parse_args()

    # Verify paths
    if not Path(args.images).exists():
        print(f"ERROR: Image directory not found: {args.images}")
        print("Run 'python scripts/prepare_kitti.py' first to download KITTI")
        sys.exit(1)
    if not Path(args.gt_labels).exists():
        print(f"ERROR: Ground truth labels not found: {args.gt_labels}")
        sys.exit(1)

    base_out = Path(args.output_dir)
    base_out.mkdir(parents=True, exist_ok=True)

    # Define benchmark modes
    modes = []

    # Mode 1: GroundingDINO alone (baseline)
    modes.append({
        "name": "1. GroundingDINO (baseline)",
        "key": "gdino_baseline",
        "args": ["--images", args.images, "--output", str(base_out / "labels_baseline"), "--config", args.config],
    })

    # Mode 2: GroundingDINO + SAM 2
    if not args.skip_sam:
        modes.append({
            "name": "2. GroundingDINO + SAM 2",
            "key": "gdino_sam",
            "args": ["--images", args.images, "--output", str(base_out / "labels_sam"), "--config", args.config, "--use-sam"],
        })

    # Mode 3: GroundingDINO + SAHI
    if not args.skip_sahi:
        modes.append({
            "name": "3. GroundingDINO + SAHI",
            "key": "gdino_sahi",
            "args": ["--images", args.images, "--output", str(base_out / "labels_sahi"), "--config", args.config, "--sahi"],
        })

    # Mode 4: GroundingDINO + SAM 2 + SAHI
    if not args.skip_sam and not args.skip_sahi:
        modes.append({
            "name": "4. GroundingDINO + SAM 2 + SAHI",
            "key": "gdino_sam_sahi",
            "args": ["--images", args.images, "--output", str(base_out / "labels_sam_sahi"), "--config", args.config, "--use-sam", "--sahi"],
        })

    # Run all modes and evaluate
    all_results = {}

    for mode in modes:
        output_dir = None
        for i, a in enumerate(mode["args"]):
            if a == "--output":
                output_dir = mode["args"][i + 1]
                break

        elapsed = run_mode(mode["name"], mode["args"], output_dir)

        print(f"\n  Evaluating {mode['name']}...")
        results = evaluate(output_dir, args.gt_labels)
        results["elapsed_seconds"] = round(elapsed, 1)
        all_results[mode["key"]] = results

    # Print comparison table
    print("\n")
    print("=" * 80)
    print("  BENCHMARK RESULTS — KITTI")
    print("=" * 80)

    header = f"{'Mode':<35} {'mAP50':>8} {'mAP75':>8} {'mAP50:95':>9} {'Prec':>7} {'Rec':>7} {'Time':>6}"
    print(f"\n{header}")
    print("-" * 80)

    for mode in modes:
        r = all_results[mode["key"]]
        s = r["summary"]

        # Compute overall precision/recall
        prec = s["total_tp"] / max(s["total_tp"] + s["total_fp"], 1)
        rec = s["total_tp"] / max(s["total_gt"], 1)

        print(
            f"{mode['name']:<35} "
            f"{s['mAP50']:>7.1%} "
            f"{s['mAP75']:>7.1%} "
            f"{s['mAP_coco']:>8.1%} "
            f"{prec:>7.1%} "
            f"{rec:>7.1%} "
            f"{r['elapsed_seconds']:>5.0f}s"
        )

    # Show improvement over baseline
    if "gdino_baseline" in all_results:
        baseline_mAP50 = all_results["gdino_baseline"]["summary"]["mAP50"]
        print(f"\n  Baseline mAP50: {baseline_mAP50:.1%}")
        for mode in modes[1:]:
            r = all_results[mode["key"]]
            delta = r["summary"]["mAP50"] - baseline_mAP50
            sign = "+" if delta >= 0 else ""
            print(f"  {mode['name']}: {sign}{delta:.1%} vs baseline")

    # Save full results
    results_file = base_out / "benchmark_results.json"
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results saved to {results_file}")


if __name__ == "__main__":
    main()
