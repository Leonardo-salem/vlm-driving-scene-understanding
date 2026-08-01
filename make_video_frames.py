import json, re, math, random, os, sys, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--predictions', required=True)
parser.add_argument('--model-name', required=True)
parser.add_argument('--output-dir', required=True)
parser.add_argument('--num-samples', type=int, default=20)
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

IMG_W, IMG_H = 1928, 1208
INTRINSIC = np.array([[2648.0, 0.0, 964.0], [0.0, 2648.0, 604.0], [0.0, 0.0, 1.0]])
EXTRINSIC = np.array([
    [-0.014968783967196942, -0.9998879633843899, -4.85357778264491e-05, 0.0],
    [0.003242381996824406, 1.2705494208814505e-22, -0.9999947418769201, 1.2200000286102295],
    [0.9998827102283637, -0.014968862590224792, 0.0032420187150516235, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])

def ego_to_pixel(x_fwd, y_lat):
    ego_pt = np.array([x_fwd, y_lat, 0.0, 1.0])
    cam_pt = EXTRINSIC @ ego_pt
    if cam_pt[2] <= 0.1:
        return None
    u = INTRINSIC[0,0] * cam_pt[0] / cam_pt[2] + INTRINSIC[0,2]
    v = INTRINSIC[1,1] * cam_pt[1] / cam_pt[2] + INTRINSIC[1,2]
    if -50 <= u <= IMG_W + 50 and -50 <= v <= IMG_H + 50:
        return (u, v)
    return None

def parse_waypoints(text):
    matches = re.findall(r't=([\d.]+)s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', text)
    if matches and len(matches) >= 6:
        return [(float(t), float(x), float(y)) for t, x, y in matches[:6]]
    return None

def extract_scene_analysis(text):
    match = re.search(r'## Scene Analysis\s*\n(.*?)(?=\n## Trajectory|\Z)', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ''

def wrap_text(text, max_chars=55):
    words = text.split()
    lines = []
    current = ''
    for w in words:
        if current and len(current) + 1 + len(w) > max_chars:
            lines.append(current)
            current = w
        else:
            current = current + ' ' + w if current else w
    if current:
        lines.append(current)
    return '\n'.join(lines)

os.chdir('.')

with open(args.predictions) as f:
    preds = json.load(f)
with open('data/processed/trajectory_val.json') as f:
    val_data = json.load(f)
id_to_image = {}
id_to_vehicle_state = {}
for item in val_data:
    id_to_image[item['id']] = 'data/' + item['images'][0]
    prompt = item['conversations'][0]['value']
    speed_m = re.search(r'Speed:\s*([\d.]+)\s*m/s', prompt)
    accel_m = re.search(r'Acceleration:\s*([-\d.]+)\s*m/s', prompt)
    steer_m = re.search(r'Steering angle:\s*([-\d.]+)', prompt)
    id_to_vehicle_state[item['id']] = {
        'speed': float(speed_m.group(1)) if speed_m else None,
        'accel': float(accel_m.group(1)) if accel_m else None,
        'steer': float(steer_m.group(1)) if steer_m else None,
    }

samples = []
for i, p in enumerate(preds):
    pred_wp = parse_waypoints(p.get('prediction', ''))
    gt_wp = parse_waypoints(p.get('ground_truth', ''))
    if not pred_wp or not gt_wp:
        continue
    errors = [math.sqrt((pw[1]-gw[1])**2 + (pw[2]-gw[2])**2) for pw, gw in zip(pred_wp, gt_wp)]
    ade = np.mean(errors)
    fde = errors[-1]
    sample_id = p.get('id', 'sample_%d' % i)
    pred_scene = extract_scene_analysis(p.get('prediction', ''))
    gt_scene = extract_scene_analysis(p.get('ground_truth', ''))
    samples.append({
        'idx': i, 'id': sample_id,
        'pred_wp': pred_wp, 'gt_wp': gt_wp,
        'ade': ade, 'fde': fde,
        'image_path': id_to_image.get(sample_id, ''),
        'vehicle_state': id_to_vehicle_state.get(sample_id, {}),
        'pred_scene': pred_scene, 'gt_scene': gt_scene,
    })

print('Total valid: %d' % len(samples))

non_outliers = [s for s in samples if s['fde'] <= 50]
outliers = [s for s in samples if s['fde'] > 50]

random.seed(args.seed)
n_normal = min(args.num_samples - 1, len(non_outliers)) if outliers else min(args.num_samples, len(non_outliers))
picks = random.sample(non_outliers, n_normal)
if outliers:
    picks.append(random.choice(outliers))
random.shuffle(picks)

frame_dir = args.output_dir + '/video_frames'
os.makedirs(frame_dir, exist_ok=True)

for frame_idx, sample in enumerate(picks):
    fig = plt.figure(figsize=(24, 10))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.6, 0.8, 1], height_ratios=[0.6, 1, 1],
                          hspace=0.3, wspace=0.2)

    # Image overlay
    ax_img = fig.add_subplot(gs[:, 0])
    try:
        img = Image.open(sample['image_path'])
        ax_img.imshow(img)
    except Exception as e:
        ax_img.text(0.5, 0.5, 'Image not found', ha='center', va='center',
                    transform=ax_img.transAxes, fontsize=16, color='red')

    gt_pixels = []
    for t, x, y in sample['gt_wp']:
        px = ego_to_pixel(x, y)
        if px:
            gt_pixels.append((t, px[0], px[1]))

    pred_pixels = []
    for t, x, y in sample['pred_wp']:
        px = ego_to_pixel(x, y)
        if px:
            pred_pixels.append((t, px[0], px[1]))

    if gt_pixels:
        ax_img.plot([p[1] for p in gt_pixels], [p[2] for p in gt_pixels],
                    'o-', color='lime', linewidth=4, markersize=12,
                    markeredgecolor='darkgreen', markeredgewidth=2, label='Ground Truth', zorder=5)
        for t_val, u, v in gt_pixels:
            if 0 <= u <= IMG_W and 0 <= v <= IMG_H:
                ax_img.annotate('%.1fs' % t_val, (u, v), textcoords='offset points',
                               xytext=(10, -15), fontsize=9, color='lime', fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))

    if pred_pixels:
        ax_img.plot([p[1] for p in pred_pixels], [p[2] for p in pred_pixels],
                    's-', color='red', linewidth=4, markersize=12,
                    markeredgecolor='darkred', markeredgewidth=2, label='Prediction', zorder=5)

    if gt_pixels or pred_pixels:
        ax_img.legend(fontsize=13, loc='upper right',
                      facecolor='black', edgecolor='white', labelcolor='white')
    if not gt_pixels and not pred_pixels:
        ax_img.text(0.5, 0.08, 'Trajectory outside camera FOV\n(stopped vehicle or sharp turn)',
                    ha='center', va='center', transform=ax_img.transAxes, fontsize=14,
                    color='yellow', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.8))
    title = 'Sample %d/%d  |  %s  |  ADE=%.3fm  FDE=%.3fm' % (
        frame_idx+1, len(picks), sample['id'], sample['ade'], sample['fde'])
    ax_img.set_title(title, fontsize=14, fontweight='bold')
    ax_img.axis('off')

    # BEV
    ax_bev = fig.add_subplot(gs[:, 1])
    pred_x = [0] + [wp[1] for wp in sample['pred_wp']]
    pred_y = [0] + [wp[2] for wp in sample['pred_wp']]
    gt_x = [0] + [wp[1] for wp in sample['gt_wp']]
    gt_y = [0] + [wp[2] for wp in sample['gt_wp']]

    ax_bev.plot(gt_y, gt_x, 'o-', color='lime', linewidth=2.5, markersize=9,
                markeredgecolor='darkgreen', label='GT', zorder=3)
    ax_bev.plot(pred_y, pred_x, 's-', color='red', linewidth=2.5, markersize=9,
                markeredgecolor='darkred', label='Pred', zorder=3)
    ax_bev.plot(0, 0, 'k^', markersize=16, label='Ego', zorder=4)

    for pw, gw in zip(sample['pred_wp'], sample['gt_wp']):
        err = math.sqrt((pw[1]-gw[1])**2 + (pw[2]-gw[2])**2)
        ax_bev.annotate('%.0fs: %.2fm' % (gw[0], err), (gw[2], gw[1]),
                       textcoords='offset points', xytext=(10, 0), fontsize=8, color='blue')

    ax_bev.set_xlabel('Lateral [m]', fontsize=10)
    ax_bev.set_ylabel('Forward [m]', fontsize=10)
    ax_bev.set_title("Bird's Eye View", fontsize=12, fontweight='bold')
    ax_bev.legend(fontsize=9, loc='upper left')
    ax_bev.grid(True, alpha=0.3)
    ax_bev.set_aspect('equal')

    # Input panel (vehicle state + model info)
    ax_input = fig.add_subplot(gs[0, 2])
    ax_input.axis('off')
    vs = sample['vehicle_state']
    input_lines = 'Model: %s' % args.model_name
    input_lines += '\nADE@3s: %.3f m  |  FDE@3s: %.3f m' % (sample['ade'], sample['fde'])
    if sample['fde'] > 50:
        input_lines += '\nWARNING: 10x scale error'
    input_lines += '\n\nInput Vehicle State:'
    if vs.get('speed') is not None:
        input_lines += '\n  Speed: %.1f m/s (%.0f km/h)' % (vs['speed'], vs['speed'] * 3.6)
    if vs.get('accel') is not None:
        input_lines += '\n  Acceleration: %.2f m/s\u00b2' % vs['accel']
    if vs.get('steer') is not None:
        input_lines += '\n  Steering angle: %.1f\u00b0' % vs['steer']
    ax_input.text(0.05, 0.95, input_lines, transform=ax_input.transAxes,
                  fontsize=9, verticalalignment='top', fontfamily='sans-serif',
                  bbox=dict(boxstyle='round', facecolor='#e0e8ff', alpha=0.9))
    ax_input.set_title('Input', fontsize=11, fontweight='bold', color='navy')

    # Predicted scene analysis
    ax_pred = fig.add_subplot(gs[1, 2])
    ax_pred.axis('off')
    pred_text = 'Predicted Scene Analysis:\n' + wrap_text(sample['pred_scene'], 50)
    ax_pred.text(0.05, 0.95, pred_text, transform=ax_pred.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='sans-serif',
                bbox=dict(boxstyle='round', facecolor='#ffe0e0', alpha=0.9))
    ax_pred.set_title('Prediction', fontsize=11, fontweight='bold', color='red')

    # GT scene analysis
    ax_gt = fig.add_subplot(gs[2, 2])
    ax_gt.axis('off')
    gt_text = 'Ground Truth Scene Analysis:\n' + wrap_text(sample['gt_scene'], 50)
    ax_gt.text(0.05, 0.95, gt_text, transform=ax_gt.transAxes,
              fontsize=9, verticalalignment='top', fontfamily='sans-serif',
              bbox=dict(boxstyle='round', facecolor='#e0ffe0', alpha=0.9))
    ax_gt.set_title('Ground Truth', fontsize=11, fontweight='bold', color='green')

    outpath = '%s/frame_%03d.png' % (frame_dir, frame_idx)
    plt.savefig(outpath, dpi=120, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print('Frame %d/20 saved' % (frame_idx+1))

print('\nAll 20 frames saved to %s/' % frame_dir)
