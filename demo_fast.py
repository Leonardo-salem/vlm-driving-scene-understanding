"""
AD-VLM Thesis — Gradio Live Demo (FAST VERSION — bf16 + merge)
Unified Multi-Task VLM for Autonomous Driving
Tasks: Visual Grounding (Talk2Car), VQA (LingoQA), Trajectory Prediction (CoVLA)

This version loads each checkpoint as a separate bf16 merged model for ~3x faster
inference compared to the 4-bit QLoRA version (demo.py / demo_4bit_backup.py).

GPU memory: ~40GB on L40 48GB (3x 4B @ ~8GB each + 1x 8B @ ~16GB)
"""

import os
import re
import json
import random
import time
import torch
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import AutoProcessor
from peft import PeftModel

os.chdir('.')

# ============ CONFIG ============

CHECKPOINTS = {
    "multitask": {
        "base": "Qwen/Qwen3-VL-4B-Instruct",
        "adapter": "results/checkpoints/qwen3-4b-multitask/checkpoint-3200",
        "class": "Qwen3VLForConditionalGeneration",
    },
    "grounding": {
        "base": "Qwen/Qwen3-VL-4B-Instruct",
        "adapter": "results/checkpoints/qwen3-4b_grounding_qlora/checkpoint-1200",
        "class": "Qwen3VLForConditionalGeneration",
    },
    "trajectory": {
        "base": "Qwen/Qwen3-VL-4B-Instruct",
        "adapter": "results/checkpoints/qwen3-4b-trajectory/checkpoint-1200",
        "class": "Qwen3VLForConditionalGeneration",
    },
    "vqa": {
        "base": "Qwen/Qwen3-VL-8B-Instruct",
        "adapter": "results/checkpoints/qwen3-8b-vqa/checkpoint-2400",
        "class": "Qwen3VLForConditionalGeneration",
    },
}

# ============ GLOBAL STATE ============

models = {}       # task_name -> merged model
processors = {}   # base_model_name -> processor

# Full test sets (loaded once at startup, metadata only)
all_grounding = []
all_vqa = []
all_trajectory = []


def load_models():
    """Load each checkpoint as a separate bf16 merged model for fast inference."""
    import importlib

    # Track which base models we've already loaded a processor for
    loaded_processors = {}

    for task_name, cfg in CHECKPOINTS.items():
        base_name = cfg["base"]
        adapter_path = cfg["adapter"]
        class_name = cfg["class"]

        print(f"Loading {task_name}: {base_name} + {adapter_path} (bf16 + merge)...")

        model_cls = getattr(importlib.import_module("transformers"), class_name)
        base_model = model_cls.from_pretrained(
            base_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )

        # Load and merge LoRA adapter
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model = model.merge_and_unload()
        model.eval()
        models[task_name] = model

        # Load processor once per base model
        if base_name not in loaded_processors:
            proc = AutoProcessor.from_pretrained(
                base_name,
                min_pixels=200704,
                max_pixels=401408,
            )
            loaded_processors[base_name] = proc

        processors[task_name] = loaded_processors[base_name]
        print(f"  {task_name} loaded and merged!")

    # Print GPU memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\nGPU memory: {allocated:.1f} GB / {total:.1f} GB")

    print("All models loaded and merged!")


def load_all_test_data():
    """Load full test sets (metadata only, no images in memory)."""
    global all_grounding, all_vqa, all_trajectory

    print("Loading test set metadata...")

    # Grounding: 2,447 test samples
    try:
        with open('data/processed/grounding_test.json') as f:
            gdata = json.load(f)
        for item in gdata:
            img_path = 'data/' + item['images'][0]
            prompt = item['conversations'][0]['value']
            expr = prompt.replace('<image>\n', '').replace(
                '[GROUNDING] Locate the following object in the driving scene: ', '')
            all_grounding.append((img_path, expr))
        print(f"  Grounding: {len(all_grounding)} test samples")
    except Exception as e:
        print(f"  Grounding load failed: {e}")

    # VQA: 500 test samples
    try:
        with open('data/processed/vqa_test.json') as f:
            vdata = json.load(f)
        for item in vdata:
            img_paths = ['data/' + p for p in item['images']]
            q = re.sub(r'<image>', '', item['conversations'][0]['value']).strip()
            q = q.replace('[VQA] ', '')
            all_vqa.append((img_paths, q))
        print(f"  VQA: {len(all_vqa)} test samples")
    except Exception as e:
        print(f"  VQA load failed: {e}")

    # Trajectory: 500 val samples
    try:
        with open('data/processed/trajectory_val.json') as f:
            tdata = json.load(f)
        for item in tdata[:500]:
            img_path = 'data/' + item['images'][0]
            prompt = item['conversations'][0]['value']
            speed_m = re.search(r'Speed:\s*([\d.]+)', prompt)
            accel_m = re.search(r'Acceleration:\s*([-\d.]+)', prompt)
            steer_m = re.search(r'Steering angle:\s*([-\d.]+)', prompt)
            speed = float(speed_m.group(1)) if speed_m else 0.0
            accel = float(accel_m.group(1)) if accel_m else 0.0
            steer = float(steer_m.group(1)) if steer_m else 0.0
            all_trajectory.append((img_path, speed, accel, steer))
        print(f"  Trajectory: {len(all_trajectory)} val samples")
    except Exception as e:
        print(f"  Trajectory load failed: {e}")


# ============ RANDOM SAMPLE LOADERS ============

def load_random_grounding():
    if not all_grounding:
        return None, "No grounding data loaded."
    img_path, expr = random.choice(all_grounding)
    try:
        img = Image.open(img_path)
    except Exception:
        return None, expr
    return img, expr

def load_random_vqa():
    if not all_vqa:
        return None, "No VQA data loaded."
    img_paths, question = random.choice(all_vqa)
    pil_images = []
    for p in img_paths:
        try:
            pil_images.append(Image.open(p))
        except Exception:
            pass
    return pil_images, question

def load_random_trajectory():
    if not all_trajectory:
        return None, 0.0, 0.0, 0.0
    img_path, speed, accel, steer = random.choice(all_trajectory)
    try:
        img = Image.open(img_path)
    except Exception:
        return None, speed, accel, steer
    return img, speed, accel, steer


# ============ INFERENCE HELPERS ============

def generate(model, processor, messages, max_new_tokens=128):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    from qwen_vl_utils import process_vision_info
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated = output_ids[0, inputs.input_ids.shape[1]:]
    return processor.decode(generated, skip_special_tokens=True).strip()


def parse_bbox(text):
    m = re.search(r'\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)', text)
    if m:
        return tuple(int(m.group(i)) for i in range(1, 5))
    m = re.search(r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', text)
    if m:
        return tuple(int(m.group(i)) for i in range(1, 5))
    return None


def parse_waypoints(text):
    matches = re.findall(r't=([\d.]+)s:\s*\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', text)
    if matches and len(matches) >= 2:
        return [(float(t), float(x), float(y)) for t, x, y in matches]
    return None


def extract_scene_analysis(text):
    m = re.search(r'## Scene Analysis\s*\n(.*?)(?=\n## Trajectory|\Z)', text, re.DOTALL)
    return m.group(1).strip() if m else text.split('## Trajectory')[0].strip()


# ============ VISUALIZATION ============

def draw_bbox_on_image(image, bbox):
    img = image.copy()
    w, h = img.size
    x1 = bbox[0] / 1000 * w
    y1 = bbox[1] / 1000 * h
    x2 = bbox[2] / 1000 * w
    y2 = bbox[3] / 1000 * h

    draw = ImageDraw.Draw(img)
    for offset in range(3):
        draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline='red')
    draw.rectangle([x1, y1 - 22, x1 + 80, y1], fill='red')
    draw.text((x1 + 4, y1 - 20), "Predicted", fill='white')
    return img


# CoVLA official camera parameters
IMG_W, IMG_H = 1928, 1208
CAM_INTRINSIC = np.array([[2648.0, 0.0, 964.0], [0.0, 2648.0, 604.0], [0.0, 0.0, 1.0]])
CAM_EXTRINSIC = np.array([
    [-0.014968783967196942, -0.9998879633843899, -4.85357778264491e-05, 0.0],
    [0.003242381996824406, 1.2705494208814505e-22, -0.9999947418769201, 1.2200000286102295],
    [0.9998827102283637, -0.014968862590224792, 0.0032420187150516235, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])

def ego_to_pixel(x_fwd, y_lat):
    ego_pt = np.array([x_fwd, y_lat, 0.0, 1.0])
    cam_pt = CAM_EXTRINSIC @ ego_pt
    if cam_pt[2] <= 0.1:
        return None
    u = CAM_INTRINSIC[0, 0] * cam_pt[0] / cam_pt[2] + CAM_INTRINSIC[0, 2]
    v = CAM_INTRINSIC[1, 1] * cam_pt[1] / cam_pt[2] + CAM_INTRINSIC[1, 2]
    if -50 <= u <= IMG_W + 50 and -50 <= v <= IMG_H + 50:
        return (u, v)
    return None


def draw_trajectory_on_image(image, waypoints):
    img = image.copy().resize((IMG_W, IMG_H))
    draw = ImageDraw.Draw(img)

    pixels = []
    for t, x, y in waypoints:
        px = ego_to_pixel(x, y)
        if px:
            pixels.append((t, px[0], px[1]))

    if not pixels:
        draw.text((IMG_W // 2 - 200, IMG_H - 60),
                  "Trajectory outside camera FOV (stopped/turning)",
                  fill='yellow')
        return img

    if len(pixels) > 1:
        line_pts = [(p[1], p[2]) for p in pixels]
        draw.line(line_pts, fill='red', width=4)

    for t_val, u, v in pixels:
        r = 8
        draw.ellipse([u - r, v - r, u + r, v + r], fill='red', outline='darkred', width=2)
        if 0 <= u <= IMG_W and 0 <= v <= IMG_H:
            draw.text((u + 12, v - 8), f'{t_val:.1f}s', fill='red')

    return img


def create_bev_plot(waypoints):
    fig, ax = plt.subplots(1, 1, figsize=(5, 6))
    xs = [0] + [wp[1] for wp in waypoints]
    ys = [0] + [wp[2] for wp in waypoints]

    ax.plot(ys, xs, 's-', color='red', linewidth=2.5, markersize=10,
            markeredgecolor='darkred', label='Predicted', zorder=3)
    ax.plot(0, 0, 'k^', markersize=16, label='Ego Vehicle', zorder=4)

    for wp in waypoints:
        ax.annotate(f'{wp[0]:.1f}s', (wp[2], wp[1]),
                    textcoords='offset points', xytext=(8, 0), fontsize=9, color='blue')

    ax.set_xlabel('Lateral [m]', fontsize=11)
    ax.set_ylabel('Forward [m]', fontsize=11)
    ax.set_title("Bird's Eye View", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout()

    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombytes('RGBA', fig.canvas.get_width_height(), buf)
    plt.close(fig)
    return img.convert('RGB')


# ============ TASK FUNCTIONS ============

def run_grounding(image, expression, model_choice):
    if image is None:
        return None, "Please upload an image or click 'Random Sample'."

    t0 = time.time()
    if model_choice == "Unified (Qwen3-4B multitask)":
        model, processor = models["multitask"], processors["multitask"]
        tag = "Unified Qwen3-4B multitask"
    else:
        model, processor = models["grounding"], processors["grounding"]
        tag = "Best Single-Task Qwen3-4B (AP50=81.0%)"

    prompt = f"[GROUNDING] Locate the following object in the driving scene: {expression}"
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]

    raw_output = generate(model, processor, messages, max_new_tokens=64)
    elapsed = time.time() - t0
    bbox = parse_bbox(raw_output)

    if bbox:
        result_img = draw_bbox_on_image(image, bbox)
        info = (f"Model: {tag}\n"
                f"Latency: {elapsed:.2f}s\n"
                f"Predicted bbox: ({bbox[0]}, {bbox[1]}), ({bbox[2]}, {bbox[3]})\n\n"
                f"Raw output: {raw_output}")
        return result_img, info
    else:
        info = (f"Model: {tag}\n"
                f"Latency: {elapsed:.2f}s\n"
                f"Could not parse bounding box.\n\n"
                f"Raw output: {raw_output}")
        return image, info


def run_vqa(images, question, model_choice):
    if not images or len(images) == 0:
        return "Please upload video frames or click 'Random Sample'."

    pil_images = []
    for img in images:
        if isinstance(img, tuple):
            pil_images.append(img[0] if isinstance(img[0], Image.Image) else Image.open(img[0]))
        elif isinstance(img, str):
            pil_images.append(Image.open(img))
        elif isinstance(img, np.ndarray):
            pil_images.append(Image.fromarray(img))
        elif isinstance(img, Image.Image):
            pil_images.append(img)
        else:
            pil_images.append(img)

    t0 = time.time()
    if model_choice == "Unified (Qwen3-4B multitask)":
        model, processor = models["multitask"], processors["multitask"]
        tag = "Unified Qwen3-4B multitask"
    else:
        model, processor = models["vqa"], processors["vqa"]
        tag = "Best Single-Task Qwen3-8B (Acc=63.2%)"

    content = []
    if len(pil_images) > 1:
        content.append({"type": "video", "video": pil_images, "fps": 1.0})
    else:
        content.append({"type": "image", "image": pil_images[0]})
    content.append({"type": "text", "text": f"[VQA] {question}"})

    messages = [
        {"role": "system", "content": "You are a helpful driving assistant. Answer the question based on the video frames from the vehicle's front camera."},
        {"role": "user", "content": content},
    ]

    raw_output = generate(model, processor, messages, max_new_tokens=128)
    elapsed = time.time() - t0
    return (f"Model: {tag}\n"
            f"Latency: {elapsed:.2f}s\n"
            f"Frames: {len(pil_images)}\n\n"
            f"Answer: {raw_output}")


def run_trajectory(image, speed, acceleration, steering, model_choice):
    if image is None:
        return None, "Please upload an image or click 'Random Sample'."

    t0 = time.time()
    if model_choice == "Unified (Qwen3-4B multitask)":
        model, processor = models["multitask"], processors["multitask"]
        tag = "Unified Qwen3-4B multitask"
    else:
        model, processor = models["trajectory"], processors["trajectory"]
        tag = "Best Single-Task Qwen3-4B (ADE=0.581m)"

    prompt = (
        "[REASONING_TRAJECTORY] Analyze this driving scene. "
        "Describe what is happening, assess potential risks, and predict the ego-vehicle "
        "trajectory for the next 3 seconds.\n\n"
        "Current vehicle state:\n"
        f"  Speed: {speed:.1f} m/s\n"
        f"  Acceleration: {acceleration:.2f} m/s\u00b2\n"
        f"  Steering angle: {steering:.1f} degrees"
    )

    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]

    raw_output = generate(model, processor, messages, max_new_tokens=300)
    elapsed = time.time() - t0
    scene = extract_scene_analysis(raw_output)
    waypoints = parse_waypoints(raw_output)

    cam_overlay = None
    if waypoints:
        cam_overlay = draw_trajectory_on_image(image, waypoints)
        wp_str = "\n".join([f"  t={t:.1f}s: ({x:.2f}, {y:.2f})" for t, x, y in waypoints])
        info = (f"Model: {tag}\n"
                f"Latency: {elapsed:.2f}s\n\n"
                f"Scene Analysis:\n{scene}\n\n"
                f"Waypoints:\n{wp_str}")
    else:
        info = (f"Model: {tag}\n"
                f"Latency: {elapsed:.2f}s\n\n"
                f"Raw output:\n{raw_output}")

    return cam_overlay, info


# ============ BUILD UI ============

def build_demo():
    model_choices_4b = ["Unified (Qwen3-4B multitask)", "Best Single-Task (Qwen3-4B)"]
    model_choices_vqa = ["Unified (Qwen3-4B multitask)", "Best Single-Task (Qwen3-8B)"]

    with gr.Blocks(title="AD-VLM Demo") as demo:
        gr.Markdown(
            "# AD-VLM: Unified Multi-Task VLM for Autonomous Driving\n"
            "**Three tasks, one model**: Visual Grounding + VQA + Trajectory Prediction\n\n"
            "Select a task tab below. Use **Random Sample** to load from the full test set, "
            "or upload your own images.\n\n"
            "*Fast mode: bf16 merged models for ~3x faster inference*"
        )

        # ==================== GROUNDING TAB ====================
        with gr.Tab("Visual Grounding"):
            gr.Markdown("### Locate an object in the driving scene")
            with gr.Row():
                with gr.Column(scale=1):
                    grnd_image = gr.Image(type="pil", label="Driving scene")
                    grnd_expr = gr.Textbox(label="Referring expression",
                                           placeholder="e.g., the white SUV on the left")
                    grnd_model = gr.Radio(model_choices_4b, value=model_choices_4b[0], label="Model")
                    with gr.Row():
                        grnd_random_btn = gr.Button("Random Sample", variant="secondary")
                        grnd_btn = gr.Button("Locate Object", variant="primary")
                with gr.Column(scale=1):
                    grnd_result_img = gr.Image(type="pil", label="Result")
                    grnd_result_text = gr.Textbox(label="Details", lines=6)

            grnd_random_btn.click(fn=load_random_grounding, outputs=[grnd_image, grnd_expr])
            grnd_btn.click(fn=run_grounding,
                           inputs=[grnd_image, grnd_expr, grnd_model],
                           outputs=[grnd_result_img, grnd_result_text])

        # ==================== VQA TAB ====================
        with gr.Tab("Visual Question Answering"):
            gr.Markdown("### Answer a driving question from video frames")
            with gr.Row():
                with gr.Column(scale=1):
                    vqa_images = gr.Gallery(label="Video frames (1-5)", columns=5, height=200,
                                            type="pil", interactive=True)
                    vqa_question = gr.Textbox(label="Question",
                                              placeholder="e.g., What are you currently doing?")
                    vqa_model = gr.Radio(model_choices_vqa, value=model_choices_vqa[0], label="Model")
                    with gr.Row():
                        vqa_random_btn = gr.Button("Random Sample", variant="secondary")
                        vqa_btn = gr.Button("Answer Question", variant="primary")
                with gr.Column(scale=1):
                    vqa_result = gr.Textbox(label="Answer", lines=10)

            vqa_random_btn.click(fn=load_random_vqa, outputs=[vqa_images, vqa_question])
            vqa_btn.click(fn=run_vqa,
                          inputs=[vqa_images, vqa_question, vqa_model],
                          outputs=[vqa_result])

        # ==================== TRAJECTORY TAB ====================
        with gr.Tab("Trajectory Prediction"):
            gr.Markdown("### Predict ego-vehicle trajectory with scene reasoning")
            with gr.Row():
                with gr.Column(scale=1):
                    traj_image = gr.Image(type="pil", label="Driving scene")
                    with gr.Row():
                        traj_speed = gr.Number(label="Speed (m/s)", value=10.0, precision=1)
                        traj_accel = gr.Number(label="Accel (m/s²)", value=0.0, precision=2)
                        traj_steer = gr.Number(label="Steering (°)", value=0.0, precision=1)
                    traj_model = gr.Radio(model_choices_4b, value=model_choices_4b[0], label="Model")
                    with gr.Row():
                        traj_random_btn = gr.Button("Random Sample", variant="secondary")
                        traj_btn = gr.Button("Predict Trajectory", variant="primary")
                with gr.Column(scale=1):
                    traj_cam_overlay = gr.Image(type="pil", label="Trajectory on Camera Image")
                    traj_result = gr.Textbox(label="Scene Analysis & Waypoints", lines=10)

            traj_random_btn.click(fn=load_random_trajectory,
                                  outputs=[traj_image, traj_speed, traj_accel, traj_steer])
            traj_btn.click(fn=run_trajectory,
                           inputs=[traj_image, traj_speed, traj_accel, traj_steer, traj_model],
                           outputs=[traj_cam_overlay, traj_result])

    return demo


# ============ MAIN ============

if __name__ == "__main__":
    load_models()
    load_all_test_data()
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
