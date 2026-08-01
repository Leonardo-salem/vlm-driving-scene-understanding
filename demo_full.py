"""Full demo: driving image + prompt + prediction + ground truth + trajectory overlay."""
import json
import re
import math
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
from PIL import Image

def parse_waypoints(text):
    matches = re.findall(r't=([\d.]+)s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', text)
    if matches and len(matches) == 6:
        return [(float(t), float(x), float(y)) for t, x, y in matches]
    return None

def wrap_text(text, width=80):
    return '\n'.join(textwrap.wrap(text, width=width))

# Load predictions from checkpoint-1450
with open('./results/metrics/trajectory/checkpoint-1450_predictions.json') as f:
    preds = json.load(f)

# Load val data for image paths
with open('./data/processed/trajectory_val.json') as f:
    val_data = json.load(f)

# Build id->image_path mapping
id_to_image = {}
for item in val_data:
    id_to_image[item['id']] = f"./data/{item['images'][0]}"

# Find the 2 correctly parsed samples
correct_samples = []
for p in preds:
    pred_wp = parse_waypoints(p['prediction'])
    gt_wp = parse_waypoints(p['ground_truth'])
    if pred_wp and gt_wp:
        ade = sum(math.sqrt((pw[1]-gw[1])**2 + (pw[2]-gw[2])**2) for pw, gw in zip(pred_wp, gt_wp)) / 6
        fde = math.sqrt((pred_wp[-1][1]-gt_wp[-1][1])**2 + (pred_wp[-1][2]-gt_wp[-1][2])**2)
        correct_samples.append({
            'id': p['id'],
            'pred_wp': pred_wp,
            'gt_wp': gt_wp,
            'pred_text': p['prediction'],
            'gt_text': p['ground_truth'],
            'human_text': p['human_text'],
            'image_path': id_to_image.get(p['id'], ''),
            'ade': ade,
            'fde': fde,
        })

# Also pick 2 wrong-format samples to show the problem
wrong_samples = []
for p in preds:
    pred_wp = parse_waypoints(p['prediction'])
    if pred_wp is None and len(wrong_samples) < 2:
        wrong_samples.append({
            'id': p['id'],
            'pred_text': p['prediction'],
            'gt_text': p['ground_truth'],
            'human_text': p['human_text'],
            'image_path': id_to_image.get(p['id'], ''),
        })

# Create demo for each correct sample
for idx, cs in enumerate(correct_samples):
    fig = plt.figure(figsize=(22, 14))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.2, 1], height_ratios=[1, 1],
                  hspace=0.3, wspace=0.3)

    # Top-left: Driving image
    ax_img = fig.add_subplot(gs[0, 0])
    try:
        img = Image.open(cs['image_path'])
        ax_img.imshow(img)
    except:
        ax_img.text(0.5, 0.5, f"Image: {cs['image_path']}", ha='center', va='center', fontsize=10)
    ax_img.set_title(f"Input Image — {cs['id']}", fontsize=14, fontweight='bold')
    ax_img.axis('off')

    # Top-right: Trajectory plot (bird's eye view)
    ax_traj = fig.add_subplot(gs[0, 1])
    pred_x = [0] + [wp[1] for wp in cs['pred_wp']]
    pred_y = [0] + [wp[2] for wp in cs['pred_wp']]
    gt_x = [0] + [wp[1] for wp in cs['gt_wp']]
    gt_y = [0] + [wp[2] for wp in cs['gt_wp']]

    ax_traj.plot(gt_y, gt_x, 'g-o', linewidth=2.5, markersize=10, label='Ground Truth', zorder=3)
    ax_traj.plot(pred_y, pred_x, 'r-s', linewidth=2.5, markersize=10, label='Prediction', zorder=3)
    ax_traj.plot(0, 0, 'k^', markersize=18, label='Ego Vehicle', zorder=4)

    for i, (pw, gw) in enumerate(zip(cs['pred_wp'], cs['gt_wp'])):
        err = math.sqrt((pw[1]-gw[1])**2 + (pw[2]-gw[2])**2)
        ax_traj.annotate(f't={gw[0]:.1f}s\n{err:.2f}m', (gw[2], gw[1]),
                         textcoords="offset points", xytext=(12, 0), fontsize=9, color='blue')

    ax_traj.set_xlabel('Lateral (y) [m]', fontsize=12)
    ax_traj.set_ylabel('Forward (x) [m]', fontsize=12)
    ax_traj.set_title(f"Trajectory (Bird's Eye View)\nADE={cs['ade']:.2f}m | FDE={cs['fde']:.2f}m",
                       fontsize=13, fontweight='bold')
    ax_traj.legend(fontsize=11, loc='upper left')
    ax_traj.grid(True, alpha=0.3)
    ax_traj.set_aspect('equal')

    # Bottom-left: Input prompt
    ax_prompt = fig.add_subplot(gs[1, 0])
    ax_prompt.axis('off')
    prompt_text = cs['human_text'].replace('<image>\n', '[IMAGE]\n')
    speed_match = re.search(r'Speed:\s*([-+]?\d*\.?\d+)\s*m/s', prompt_text)
    speed = float(speed_match.group(1)) if speed_match else 0

    prompt_display = f"INPUT PROMPT:\n{'='*60}\n{prompt_text}\n{'='*60}"
    ax_prompt.text(0.02, 0.98, prompt_display, transform=ax_prompt.transAxes,
                   fontsize=9, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax_prompt.set_title("Input Prompt", fontsize=13, fontweight='bold')

    # Bottom-right: Prediction vs Ground Truth text
    ax_text = fig.add_subplot(gs[1, 1])
    ax_text.axis('off')

    # Truncate texts for display
    pred_short = cs['pred_text']
    if len(pred_short) > 600:
        pred_short = pred_short[:300] + '\n...\n' + pred_short[-250:]
    gt_short = cs['gt_text']
    if len(gt_short) > 600:
        gt_short = gt_short[:300] + '\n...\n' + gt_short[-250:]

    comparison = (f"MODEL PREDICTION:\n{'='*50}\n{pred_short}\n\n"
                  f"GROUND TRUTH:\n{'='*50}\n{gt_short}")

    ax_text.text(0.02, 0.98, comparison, transform=ax_text.transAxes,
                 fontsize=7.5, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
    ax_text.set_title("Prediction vs Ground Truth", fontsize=13, fontweight='bold')

    plt.suptitle(f"Trajectory Demo — Checkpoint 1450 — Sample {cs['id']} (CORRECT FORMAT)",
                 fontsize=16, fontweight='bold', y=0.98)

    outpath = f'./results/metrics/trajectory/demo_correct_{idx}_{cs["id"]}.png'
    plt.savefig(outpath, dpi=120, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()

# Create demo for wrong-format samples
for idx, ws in enumerate(wrong_samples):
    fig = plt.figure(figsize=(22, 14))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.2, 1], height_ratios=[1, 1],
                  hspace=0.3, wspace=0.3)

    # Top-left: Driving image
    ax_img = fig.add_subplot(gs[0, 0])
    try:
        img = Image.open(ws['image_path'])
        ax_img.imshow(img)
    except:
        ax_img.text(0.5, 0.5, f"Image: {ws['image_path']}", ha='center', va='center', fontsize=10)
    ax_img.set_title(f"Input Image — {ws['id']}", fontsize=14, fontweight='bold')
    ax_img.axis('off')

    # Top-right: Big red X - no valid trajectory
    ax_traj = fig.add_subplot(gs[0, 1])
    ax_traj.text(0.5, 0.5, "PARSE FAILED\nWrong output format\nCannot extract waypoints",
                 ha='center', va='center', fontsize=18, color='red', fontweight='bold',
                 transform=ax_traj.transAxes)
    ax_traj.set_title("Trajectory (FAILED)", fontsize=13, fontweight='bold', color='red')
    ax_traj.axis('off')

    # Bottom-left: Input prompt
    ax_prompt = fig.add_subplot(gs[1, 0])
    ax_prompt.axis('off')
    prompt_text = ws['human_text'].replace('<image>\n', '[IMAGE]\n')
    prompt_display = f"INPUT PROMPT:\n{'='*60}\n{prompt_text}\n{'='*60}"
    ax_prompt.text(0.02, 0.98, prompt_display, transform=ax_prompt.transAxes,
                   fontsize=9, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax_prompt.set_title("Input Prompt", fontsize=13, fontweight='bold')

    # Bottom-right: Prediction vs Ground Truth
    ax_text = fig.add_subplot(gs[1, 1])
    ax_text.axis('off')

    pred_short = ws['pred_text']
    if len(pred_short) > 600:
        pred_short = pred_short[:300] + '\n...\n' + pred_short[-250:]
    gt_short = ws['gt_text']
    if len(gt_short) > 600:
        gt_short = gt_short[:300] + '\n...\n' + gt_short[-250:]

    comparison = (f"MODEL PREDICTION (WRONG FORMAT):\n{'='*50}\n{pred_short}\n\n"
                  f"EXPECTED FORMAT (Ground Truth):\n{'='*50}\n{gt_short}")

    ax_text.text(0.02, 0.98, comparison, transform=ax_text.transAxes,
                 fontsize=7.5, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.8))
    ax_text.set_title("Prediction vs Ground Truth", fontsize=13, fontweight='bold', color='red')

    plt.suptitle(f"Trajectory Demo — Checkpoint 1450 — Sample {ws['id']} (WRONG FORMAT)",
                 fontsize=16, fontweight='bold', color='red', y=0.98)

    outpath = f'./results/metrics/trajectory/demo_wrong_{idx}_{ws["id"]}.png'
    plt.savefig(outpath, dpi=120, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()

print("\nDone! Created demos for 2 correct + 2 wrong format samples.")
