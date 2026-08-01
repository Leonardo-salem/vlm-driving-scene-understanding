"""Create visual demo comparing predicted vs GT trajectories for correctly parsed samples."""
import json
import re
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path

def parse_waypoints(text):
    matches = re.findall(r't=([\d.]+)s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', text)
    if matches and len(matches) == 6:
        return [(float(t), float(x), float(y)) for t, x, y in matches]
    return None

def compute_ade(pred_wp, gt_wp):
    """Compute ADE between pred and GT waypoints."""
    errors = [math.sqrt((p[1]-g[1])**2 + (p[2]-g[2])**2) for p, g in zip(pred_wp, gt_wp)]
    return sum(errors) / len(errors)

def compute_fde(pred_wp, gt_wp):
    return math.sqrt((pred_wp[-1][1]-gt_wp[-1][1])**2 + (pred_wp[-1][2]-gt_wp[-1][2])**2)

# Load predictions
with open('./results/metrics/trajectory/checkpoint-1450_predictions.json') as f:
    preds = json.load(f)

# Find correctly parsed samples
correct_samples = []
for p in preds:
    pred_wp = parse_waypoints(p['prediction'])
    gt_wp = parse_waypoints(p['ground_truth'])
    if pred_wp and gt_wp:
        ade = compute_ade(pred_wp, gt_wp)
        fde = compute_fde(pred_wp, gt_wp)
        correct_samples.append({
            'id': p['id'],
            'pred_wp': pred_wp,
            'gt_wp': gt_wp,
            'ade': ade,
            'fde': fde,
            'pred_text': p['prediction'],
            'gt_text': p['ground_truth'],
            'human_text': p['human_text'],
        })

print(f"Found {len(correct_samples)} correctly parsed samples")

for cs in correct_samples:
    print(f"\nSample {cs['id']}:")
    print(f"  ADE = {cs['ade']:.3f}m")
    print(f"  FDE = {cs['fde']:.3f}m")
    print(f"  Pred waypoints: {[(round(x,2), round(y,2)) for _,x,y in cs['pred_wp']]}")
    print(f"  GT   waypoints: {[(round(x,2), round(y,2)) for _,x,y in cs['gt_wp']]}")

# Create demo figure
fig, axes = plt.subplots(1, len(correct_samples), figsize=(8*len(correct_samples), 7))
if len(correct_samples) == 1:
    axes = [axes]

for idx, cs in enumerate(correct_samples):
    ax = axes[idx]

    # Plot trajectories (bird's eye view: x=forward, y=lateral)
    pred_x = [0] + [wp[1] for wp in cs['pred_wp']]
    pred_y = [0] + [wp[2] for wp in cs['pred_wp']]
    gt_x = [0] + [wp[1] for wp in cs['gt_wp']]
    gt_y = [0] + [wp[2] for wp in cs['gt_wp']]

    ax.plot(gt_y, gt_x, 'g-o', linewidth=2, markersize=8, label='Ground Truth', zorder=3)
    ax.plot(pred_y, pred_x, 'r-s', linewidth=2, markersize=8, label='Prediction (ckpt-1450)', zorder=3)
    ax.plot(0, 0, 'k^', markersize=15, label='Ego vehicle', zorder=4)

    # Add time labels
    for i, wp in enumerate(cs['gt_wp']):
        ax.annotate(f't={wp[0]:.1f}s', (wp[2], wp[1]), textcoords="offset points",
                    xytext=(10, 5), fontsize=8, color='green')

    # Add error at each point
    for i, (pred, gt) in enumerate(zip(cs['pred_wp'], cs['gt_wp'])):
        err = math.sqrt((pred[1]-gt[1])**2 + (pred[2]-gt[2])**2)
        mid_x = (pred[1] + gt[1]) / 2
        mid_y = (pred[2] + gt[2]) / 2
        ax.annotate(f'{err:.2f}m', (mid_y, mid_x), textcoords="offset points",
                    xytext=(5, -10), fontsize=7, color='blue', alpha=0.7)

    # Extract speed from prompt
    speed_match = re.search(r'Speed:\s*([-+]?\d*\.?\d+)\s*m/s', cs['human_text'])
    speed = float(speed_match.group(1)) if speed_match else 0

    ax.set_xlabel('Lateral (y) [m]', fontsize=12)
    ax.set_ylabel('Forward (x) [m]', fontsize=12)
    ax.set_title(f"Sample {cs['id']}\nSpeed={speed:.1f}m/s | ADE={cs['ade']:.2f}m | FDE={cs['fde']:.2f}m", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('./results/metrics/trajectory/demo_checkpoint_1450.png', dpi=150, bbox_inches='tight')
print(f"\nSaved demo to results/metrics/trajectory/demo_checkpoint_1450.png")

# Also create a figure showing the format distribution problem
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 6))
categories = {
    'Correct\n(t=0.5s: (x,y))': 2,
    'Waypoint heading\n+ tuple': 19,
    'Waypoint heading\n+ other': 10,
    'Table format': 6,
    'Other': 13,
}
bars = ax2.bar(categories.keys(), categories.values(), color=['green', 'orange', 'red', 'red', 'gray'])
bars[0].set_edgecolor('darkgreen')
bars[0].set_linewidth(2)
ax2.set_ylabel('Count (out of 50)', fontsize=12)
ax2.set_title('Checkpoint-1450: Output Format Distribution\n(Only 4% match the expected format)', fontsize=13)
for bar, val in zip(bars, categories.values()):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, str(val),
             ha='center', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('./results/metrics/trajectory/format_distribution_1450.png', dpi=150, bbox_inches='tight')
print(f"Saved format distribution to results/metrics/trajectory/format_distribution_1450.png")
