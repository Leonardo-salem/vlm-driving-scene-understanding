"""Demo: overlay predicted + GT trajectory on the driving image.

Uses official CoVLA camera intrinsics and extrinsics from the HuggingFace dataset.
"""
import json
import re
import math
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# === Official CoVLA camera parameters ===
IMG_W, IMG_H = 1928, 1208

INTRINSIC = np.array([
    [2648.0, 0.0, 964.0],
    [0.0, 2648.0, 604.0],
    [0.0, 0.0, 1.0]
])

EXTRINSIC = np.array([
    [-0.014968783967196942, -0.9998879633843899, -4.85357778264491e-05, 0.0],
    [0.003242381996824406, 1.2705494208814505e-22, -0.9999947418769201, 1.2200000286102295],
    [0.9998827102283637, -0.014968862590224792, 0.0032420187150516235, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])


def ego_to_pixel(x_fwd, y_lat):
    """Project ego-frame ground point (x=forward, y=lateral) to image pixel.
    
    Uses the full extrinsic matrix from CoVLA dataset.
    Returns (u, v) pixel coordinates or None if behind camera / out of frame.
    """
    ego_pt = np.array([x_fwd, y_lat, 0.0, 1.0])
    cam_pt = EXTRINSIC @ ego_pt
    
    if cam_pt[2] <= 0.1:
        return None
    
    u = INTRINSIC[0, 0] * cam_pt[0] / cam_pt[2] + INTRINSIC[0, 2]
    v = INTRINSIC[1, 1] * cam_pt[1] / cam_pt[2] + INTRINSIC[1, 2]
    
    if -50 <= u <= IMG_W + 50 and -50 <= v <= IMG_H + 50:
        return (u, v)
    return None


def parse_waypoints(text):
    """Extract 6 trajectory waypoints from model output text."""
    matches = re.findall(r't=([\d.]+)s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', text)
    if matches and len(matches) >= 6:
        return [(float(t), float(x), float(y)) for t, x, y in matches[:6]]
    return None


def compute_errors(pred_wp, gt_wp):
    """Compute ADE and FDE from waypoint lists."""
    errors = [math.sqrt((pw[1]-gw[1])**2 + (pw[2]-gw[2])**2) 
              for pw, gw in zip(pred_wp, gt_wp)]
    ade = np.mean(errors)
    fde = errors[-1]
    return ade, fde


def draw_trajectory_overlay(ax, sample, image_path):
    """Draw GT and predicted trajectories on the image."""
    try:
        img = Image.open(image_path)
        ax.imshow(img)
    except Exception as e:
        ax.text(0.5, 0.5, f"Cannot load image:\n{e}", ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        return

    # Project and draw GT (green)
    gt_pixels = []
    for t, x, y in sample['gt_wp']:
        px = ego_to_pixel(x, y)
        if px:
            gt_pixels.append((t, px[0], px[1]))

    # Project and draw predictions (red)
    pred_pixels = []
    for t, x, y in sample['pred_wp']:
        px = ego_to_pixel(x, y)
        if px:
            pred_pixels.append((t, px[0], px[1]))

    if gt_pixels:
        ax.plot([p[1] for p in gt_pixels], [p[2] for p in gt_pixels],
                'o-', color='lime', linewidth=3, markersize=10,
                markeredgecolor='darkgreen', markeredgewidth=1.5, label='Ground Truth', zorder=5)
        for t_val, u, v in gt_pixels:
            if 0 <= u <= IMG_W and 0 <= v <= IMG_H:
                ax.annotate(f'{t_val:.1f}s', (u, v), textcoords="offset points",
                           xytext=(8, -12), fontsize=8, color='lime', fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.6))

    if pred_pixels:
        ax.plot([p[1] for p in pred_pixels], [p[2] for p in pred_pixels],
                's-', color='red', linewidth=3, markersize=10,
                markeredgecolor='darkred', markeredgewidth=1.5, label='Prediction', zorder=5)

    ax.legend(fontsize=11, loc='upper right',
              facecolor='black', edgecolor='white', labelcolor='white')
    ax.axis('off')


def draw_bev(ax, sample):
    """Draw bird's eye view of GT and predicted trajectories."""
    pred_x = [0] + [wp[1] for wp in sample['pred_wp']]
    pred_y = [0] + [wp[2] for wp in sample['pred_wp']]
    gt_x = [0] + [wp[1] for wp in sample['gt_wp']]
    gt_y = [0] + [wp[2] for wp in sample['gt_wp']]

    ax.plot(gt_y, gt_x, 'o-', color='lime', linewidth=2.5, markersize=10,
            markeredgecolor='darkgreen', label='Ground Truth', zorder=3)
    ax.plot(pred_y, pred_x, 's-', color='red', linewidth=2.5, markersize=10,
            markeredgecolor='darkred', label='Prediction', zorder=3)
    ax.plot(0, 0, 'k^', markersize=18, label='Ego Vehicle', zorder=4)

    for pw, gw in zip(sample['pred_wp'], sample['gt_wp']):
        err = math.sqrt((pw[1]-gw[1])**2 + (pw[2]-gw[2])**2)
        ax.annotate(f't={gw[0]:.1f}s\n{err:.2f}m', (gw[2], gw[1]),
                   textcoords="offset points", xytext=(12, 0), fontsize=9, color='blue')

    ax.set_xlabel('Lateral (y) [m]', fontsize=12)
    ax.set_ylabel('Forward (x) [m]', fontsize=12)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')


def main():
    parser = argparse.ArgumentParser(description="Trajectory overlay visualization")
    parser.add_argument('--predictions', required=True, help='Path to predictions JSON')
    parser.add_argument('--val-data', default='data/processed/trajectory_val.json')
    parser.add_argument('--output-dir', default='results/visualizations/trajectory')
    parser.add_argument('--model-name', default='Model')
    parser.add_argument('--num-samples', type=int, default=8, help='Number of samples to visualize')
    args = parser.parse_args()

    # Load predictions
    with open(args.predictions) as f:
        preds = json.load(f)
    print(f'Loaded {len(preds)} predictions')

    # Load val data for image paths
    with open(args.val_data) as f:
        val_data = json.load(f)
    id_to_image = {item['id']: f"data/{item['images'][0]}" for item in val_data}

    # Parse and compute errors
    samples = []
    for i, p in enumerate(preds):
        pred_wp = parse_waypoints(p.get('prediction', ''))
        gt_wp = parse_waypoints(p.get('ground_truth', ''))
        if not pred_wp or not gt_wp:
            continue
        ade, fde = compute_errors(pred_wp, gt_wp)
        sample_id = p.get('id', f'sample_{i}')
        samples.append({
            'idx': i, 'id': sample_id,
            'pred_wp': pred_wp, 'gt_wp': gt_wp,
            'ade': ade, 'fde': fde,
            'image_path': id_to_image.get(sample_id, ''),
            'pred_text': p.get('prediction', ''),
            'gt_text': p.get('ground_truth', ''),
        })

    print(f'Parsed {len(samples)} valid samples')
    if not samples:
        print('No valid samples found!')
        return

    # Sort by ADE
    samples.sort(key=lambda s: s['ade'])
    
    # Select diverse samples: best, median, worst (non-outlier), and an outlier if exists
    n = len(samples)
    outliers = [s for s in samples if s['fde'] > 50]
    non_outliers = [s for s in samples if s['fde'] <= 50]
    
    picks = []
    if non_outliers:
        picks.append(('Best', non_outliers[0]))
        picks.append(('P25', non_outliers[len(non_outliers)//4]))
        picks.append(('Median', non_outliers[len(non_outliers)//2]))
        picks.append(('P75', non_outliers[3*len(non_outliers)//4]))
        picks.append(('P90', non_outliers[min(int(0.9*len(non_outliers)), len(non_outliers)-1)]))
        picks.append(('Worst (non-outlier)', non_outliers[-1]))
    if outliers:
        picks.append(('Outlier (10x scale)', outliers[0]))
    
    picks = picks[:args.num_samples]

    import os
    os.makedirs(args.output_dir, exist_ok=True)

    # Individual plots (image overlay + BEV side by side)
    for label, sample in picks:
        fig, axes = plt.subplots(1, 2, figsize=(24, 8))
        
        draw_trajectory_overlay(axes[0], sample, sample['image_path'])
        axes[0].set_title(f"{label} — {sample['id']}\nADE={sample['ade']:.3f}m | FDE={sample['fde']:.3f}m",
                         fontsize=13, fontweight='bold')
        
        draw_bev(axes[1], sample)
        axes[1].set_title(f"Bird's Eye View\nADE={sample['ade']:.3f}m | FDE={sample['fde']:.3f}m",
                         fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        safe_label = label.replace(' ', '_').replace('(', '').replace(')', '').lower()
        outpath = os.path.join(args.output_dir, f"overlay_{safe_label}_{sample['id']}.png")
        plt.savefig(outpath, dpi=150, bbox_inches='tight')
        print(f'Saved: {outpath}')
        plt.close()

    # Grid view: 2x3 or 2x4 with image overlays only
    ncols = min(len(picks), 4)
    nrows = math.ceil(len(picks) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8*ncols, 6*nrows))
    if nrows == 1:
        axes = [axes]
    axes_flat = [ax for row in axes for ax in (row if hasattr(row, '__iter__') else [row])]
    
    for i, (label, sample) in enumerate(picks):
        if i >= len(axes_flat):
            break
        ax = axes_flat[i]
        draw_trajectory_overlay(ax, sample, sample['image_path'])
        ax.set_title(f"{label}\nADE={sample['ade']:.2f}m | FDE={sample['fde']:.2f}m",
                     fontsize=11, fontweight='bold')
    
    for i in range(len(picks), len(axes_flat)):
        axes_flat[i].axis('off')
    
    plt.suptitle(f"Trajectory Predictions — {args.model_name}",
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    outpath = os.path.join(args.output_dir, 'overlay_grid.png')
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f'Saved grid: {outpath}')
    plt.close()

    # Print summary stats
    all_ade = [s['ade'] for s in samples]
    all_fde = [s['fde'] for s in samples]
    no_ade = [s['ade'] for s in non_outliers]
    no_fde = [s['fde'] for s in non_outliers]
    print(f'\n=== Summary ({len(samples)} samples, {len(outliers)} outliers) ===')
    print(f'  All: Mean ADE={np.mean(all_ade):.3f}m, Mean FDE={np.mean(all_fde):.3f}m')
    print(f'  All: Median ADE={np.median(all_ade):.3f}m, Median FDE={np.median(all_fde):.3f}m')
    if non_outliers:
        print(f'  W/o outliers ({len(non_outliers)}): Mean ADE={np.mean(no_ade):.3f}m, Mean FDE={np.mean(no_fde):.3f}m')
    print(f'  Outlier indices: {[s["idx"] for _, s in picks if s["fde"] > 50]}')


if __name__ == '__main__':
    main()
