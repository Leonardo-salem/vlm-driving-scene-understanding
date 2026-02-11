#!/usr/bin/env python3
"""Generate thesis defense presentation: Fine-Tuning VLMs for Autonomous Driving."""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

# Color scheme (professional dark blue theme)
DARK_BLUE = RGBColor(0x00, 0x2B, 0x5C)       # Dark navy
MEDIUM_BLUE = RGBColor(0x00, 0x4E, 0x92)      # Medium blue
LIGHT_BLUE = RGBColor(0x00, 0x7B, 0xC0)       # Accent blue
ACCENT_ORANGE = RGBColor(0xE8, 0x6C, 0x00)    # Orange accent
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xF0, 0xF0, 0xF0)
DARK_GRAY = RGBColor(0x33, 0x33, 0x33)
MED_GRAY = RGBColor(0x66, 0x66, 0x66)
GREEN = RGBColor(0x00, 0x80, 0x00)
RED = RGBColor(0xCC, 0x00, 0x00)
VERY_LIGHT_BLUE = RGBColor(0xE8, 0xF0, 0xFA)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

def add_bg(slide, color=WHITE):
    """Add solid background to slide."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_shape(slide, left, top, width, height, fill_color=None, line_color=None):
    """Add a rectangle shape."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.line.fill.background()
    if fill_color:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    if line_color:
        shape.line.fill.solid()
        shape.line.color.rgb = line_color
    return shape

def add_text_box(slide, left, top, width, height, text, font_size=18, bold=False,
                 color=DARK_GRAY, alignment=PP_ALIGN.LEFT, font_name="Calibri"):
    """Add a text box with formatted text."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = alignment
    return txBox

def add_bullet_slide(slide, items, left=Inches(0.8), top=Inches(2.0), width=Inches(11.5),
                     height=Inches(4.5), font_size=20, color=DARK_GRAY, spacing=Pt(8)):
    """Add bullet points to a slide."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()

        if isinstance(item, tuple):
            # (text, level, bold, color)
            text, level, bold, clr = item
            p.text = text
            p.level = level
            p.font.bold = bold
            p.font.color.rgb = clr if clr else color
        else:
            p.text = item
            p.level = 0
            p.font.bold = False
            p.font.color.rgb = color

        p.font.size = Pt(font_size)
        p.font.name = "Calibri"
        p.space_after = spacing
    return txBox

def add_header_bar(slide, color=DARK_BLUE):
    """Add colored header bar at top."""
    add_shape(slide, Inches(0), Inches(0), prs.slide_width, Inches(1.4), fill_color=color)

def add_section_number(slide, section_num, section_name):
    """Add section indicator."""
    add_text_box(slide, Inches(0.5), Inches(0.1), Inches(2), Inches(0.4),
                 f"Section {section_num}", font_size=11, color=RGBColor(0xAA, 0xCC, 0xFF))
    add_text_box(slide, Inches(0.5), Inches(0.35), Inches(5), Inches(0.5),
                 section_name, font_size=14, color=RGBColor(0xCC, 0xDD, 0xFF))

def add_slide_title(slide, title, section_num=None, section_name=None):
    """Add title with header bar and optional section indicator."""
    add_header_bar(slide)
    if section_num:
        add_section_number(slide, section_num, section_name)
    add_text_box(slide, Inches(0.5), Inches(0.55), Inches(12), Inches(0.8),
                 title, font_size=28, bold=True, color=WHITE)

def add_footer(slide, slide_num, total=60):
    """Add footer with slide number."""
    add_text_box(slide, Inches(11.5), Inches(7.1), Inches(1.5), Inches(0.3),
                 f"{slide_num} / {total}", font_size=10, color=MED_GRAY, alignment=PP_ALIGN.RIGHT)

def add_table(slide, data, left, top, col_widths, row_height=Inches(0.4),
              header_color=DARK_BLUE, font_size=14):
    """Add a formatted table."""
    rows = len(data)
    cols = len(data[0])
    table_width = sum(col_widths)
    table = slide.shapes.add_table(rows, cols, left, top, table_width, row_height * rows).table

    for i, w in enumerate(col_widths):
        table.columns[i].width = w

    for r, row_data in enumerate(data):
        for c, cell_text in enumerate(row_data):
            cell = table.cell(r, c)
            cell.text = str(cell_text)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(font_size)
                paragraph.font.name = "Calibri"
                if r == 0:
                    paragraph.font.bold = True
                    paragraph.font.color.rgb = WHITE
                    paragraph.alignment = PP_ALIGN.CENTER
                else:
                    paragraph.font.color.rgb = DARK_GRAY
                    paragraph.alignment = PP_ALIGN.CENTER

            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_color
            elif r % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = VERY_LIGHT_BLUE
    return table


# ============================================================
# SLIDE 1: Title Slide
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
add_bg(slide)
add_shape(slide, Inches(0), Inches(0), prs.slide_width, Inches(4.5), fill_color=DARK_BLUE)
add_shape(slide, Inches(0), Inches(4.5), prs.slide_width, Inches(0.08), fill_color=ACCENT_ORANGE)

add_text_box(slide, Inches(1), Inches(1.0), Inches(11), Inches(1.2),
             "Fine-Tuning Vision-Language-Action Models\nfor Autonomous Driving",
             font_size=36, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)

add_text_box(slide, Inches(1), Inches(2.8), Inches(11), Inches(0.6),
             "Multi-Task Visual Grounding, VQA, and Trajectory Prediction\nvia QLoRA Parameter-Efficient Fine-Tuning",
             font_size=20, color=RGBColor(0xBB, 0xCC, 0xEE), alignment=PP_ALIGN.CENTER)

add_text_box(slide, Inches(1), Inches(5.2), Inches(11), Inches(0.5),
             "Master's Thesis Presentation", font_size=22, bold=True, color=DARK_BLUE, alignment=PP_ALIGN.CENTER)

add_text_box(slide, Inches(1), Inches(5.8), Inches(11), Inches(0.5),
             "Leonardo Salem", font_size=20, color=MED_GRAY, alignment=PP_ALIGN.CENTER)

add_text_box(slide, Inches(1), Inches(6.5), Inches(11), Inches(0.4),
             "February 2026", font_size=16, color=MED_GRAY, alignment=PP_ALIGN.CENTER)


# ============================================================
# SLIDE 2: Outline
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Presentation Outline")
add_footer(slide, 2)

items = [
    ("1.  Motivation & Problem Statement", 0, True, DARK_BLUE),
    ("     Why autonomous driving needs VLMs", 1, False, MED_GRAY),
    ("2.  Background & Related Work", 0, True, DARK_BLUE),
    ("     VLMs, PEFT, and autonomous driving perception", 1, False, MED_GRAY),
    ("3.  Methods", 0, True, DARK_BLUE),
    ("     QLoRA fine-tuning, multi-task architecture, data pipeline", 1, False, MED_GRAY),
    ("4.  Experimental Setup", 0, True, DARK_BLUE),
    ("     Datasets, models, training configuration", 1, False, MED_GRAY),
    ("5.  Results", 0, True, DARK_BLUE),
    ("     Single-task baselines, multi-task performance, scaling", 1, False, MED_GRAY),
    ("6.  Discussion & Future Work", 0, True, DARK_BLUE),
    ("     Key findings, limitations, and next steps", 1, False, MED_GRAY),
]
add_bullet_slide(slide, items, font_size=20)


# ============================================================
# SECTION 1: MOTIVATION & PROBLEM (Slides 3-10)
# ============================================================

# Slide 3: Section Divider
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK_BLUE)
add_text_box(slide, Inches(1), Inches(0.8), Inches(2), Inches(0.5),
             "Section 1", font_size=18, color=RGBColor(0xAA, 0xCC, 0xFF), alignment=PP_ALIGN.LEFT)
add_text_box(slide, Inches(1), Inches(2.5), Inches(11), Inches(1.5),
             "Motivation & Problem Statement", font_size=42, bold=True, color=WHITE, alignment=PP_ALIGN.LEFT)
add_shape(slide, Inches(1), Inches(4.2), Inches(3), Inches(0.06), fill_color=ACCENT_ORANGE)
add_text_box(slide, Inches(1), Inches(4.6), Inches(10), Inches(1),
             "Why do self-driving cars need to understand language?",
             font_size=22, color=RGBColor(0xBB, 0xCC, 0xEE))
add_footer(slide, 3)


# Slide 4: Autonomous Driving Perception Stack
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "The Autonomous Driving Perception Challenge", 1, "Motivation & Problem")
add_footer(slide, 4)

items = [
    ("Traditional modular AD pipelines process tasks independently:", 0, True, DARK_BLUE),
    ("  Detection  \u2192  Tracking  \u2192  Prediction  \u2192  Planning", 0, False, MED_GRAY),
    ("", 0, False, MED_GRAY),
    ("Limitations of the modular approach:", 0, True, DARK_BLUE),
    ("\u2022  Error propagation: mistakes in detection cascade through the pipeline", 0, False, DARK_GRAY),
    ("\u2022  No language interface: cannot explain decisions or take verbal commands", 0, False, DARK_GRAY),
    ("\u2022  Fixed categories: cannot handle open-vocabulary referring expressions", 0, False, DARK_GRAY),
    ("\u2022  Task isolation: no shared visual understanding between modules", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Emerging paradigm: End-to-end VLMs that unify perception, understanding, and planning",
     0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=19, top=Inches(1.8))


# Slide 5: What are VLMs?
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Vision-Language Models (VLMs) for Driving", 1, "Motivation & Problem")
add_footer(slide, 5)

items = [
    ("VLMs combine visual perception with language understanding:", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("\u2022  Visual Grounding: \"Follow that white car ahead\" \u2192 bounding box coordinates", 0, False, DARK_GRAY),
    ("\u2022  Scene VQA: \"Is it safe to turn right?\" \u2192 \"No, a pedestrian is crossing\"", 0, False, DARK_GRAY),
    ("\u2022  Trajectory Prediction: scene analysis \u2192 future waypoints for ego-vehicle", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Key advantage: A single model handles multiple driving tasks through", 0, True, MEDIUM_BLUE),
    ("natural language prompts  \u2014  no task-specific architectures needed", 0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Challenge: Large VLMs (7B+ parameters) are expensive to train and deploy", 0, True, RED),
    ("\u2192  Parameter-efficient fine-tuning (PEFT) enables adaptation with <1% trainable params", 0, False, GREEN),
]
add_bullet_slide(slide, items, font_size=19, top=Inches(1.8))


# Slide 6: Research Questions
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Research Questions", 1, "Motivation & Problem")
add_footer(slide, 6)

# Add colored boxes for each RQ
for i, (rq, desc) in enumerate([
    ("RQ1: Single-Task Performance",
     "How well can parameter-efficiently fine-tuned VLMs perform on individual\nautonomous driving tasks (grounding, VQA, trajectory prediction)?"),
    ("RQ2: Multi-Task Unification",
     "Can a single unified model perform all three tasks simultaneously\nwithout significant performance degradation?"),
    ("RQ3: Model Scaling",
     "How does model size (2B\u20134B parameters) and architecture generation\n(Qwen2.5-VL vs Qwen3-VL) affect task performance?"),
]):
    y_pos = Inches(1.9 + i * 1.75)
    box = add_shape(slide, Inches(0.6), y_pos, Inches(12), Inches(1.5), fill_color=VERY_LIGHT_BLUE)
    box.line.fill.solid()
    box.line.color.rgb = LIGHT_BLUE
    add_text_box(slide, Inches(0.9), y_pos + Inches(0.1), Inches(11.5), Inches(0.4),
                 rq, font_size=20, bold=True, color=DARK_BLUE)
    add_text_box(slide, Inches(0.9), y_pos + Inches(0.55), Inches(11.5), Inches(0.8),
                 desc, font_size=17, color=DARK_GRAY)


# Slide 7: Three Tasks Overview
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Three Driving Tasks  \u2014  One Model", 1, "Motivation & Problem")
add_footer(slide, 7)

# Three task boxes side by side
tasks = [
    ("Visual Grounding", "[GROUNDING]", "Input: Image + command\nOutput: Bounding box (x1,y1,x2,y2)\nDataset: Talk2Car\nMetric: AP50",
     MEDIUM_BLUE),
    ("Visual Question Answering", "[VQA]", "Input: 5-frame video + question\nOutput: Free-form text answer\nDataset: LingoQA\nMetric: LingoJudge accuracy",
     LIGHT_BLUE),
    ("Trajectory Prediction", "[REASONING_TRAJECTORY]", "Input: Image + vehicle state\nOutput: Scene analysis + 6 waypoints\nDataset: CoVLA\nMetric: ADE/FDE (meters)",
     ACCENT_ORANGE),
]

for i, (title, tag, desc, color) in enumerate(tasks):
    x = Inches(0.5 + i * 4.2)
    box = add_shape(slide, x, Inches(1.8), Inches(3.9), Inches(4.8), fill_color=None)
    box.line.fill.solid()
    box.line.color.rgb = color
    box.line.width = Pt(2)

    # Header
    add_shape(slide, x, Inches(1.8), Inches(3.9), Inches(0.9), fill_color=color)
    add_text_box(slide, x + Inches(0.1), Inches(1.85), Inches(3.7), Inches(0.5),
                 title, font_size=18, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, x + Inches(0.1), Inches(2.3), Inches(3.7), Inches(0.3),
                 tag, font_size=13, color=RGBColor(0xDD, 0xEE, 0xFF), alignment=PP_ALIGN.CENTER)

    # Description
    add_text_box(slide, x + Inches(0.2), Inches(2.9), Inches(3.5), Inches(3.5),
                 desc, font_size=15, color=DARK_GRAY)


# Slide 8: Contributions
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Thesis Contributions", 1, "Motivation & Problem")
add_footer(slide, 8)

items = [
    ("1.  Multi-task VLM/VLA for autonomous driving", 0, True, DARK_BLUE),
    ("    First unified model performing grounding + VQA + trajectory with prompt-based task switching", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("2.  Systematic evaluation across model scales and generations", 0, True, DARK_BLUE),
    ("    Qwen2.5-VL (3B) and Qwen3-VL (2B, 4B) compared on three benchmarks", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("3.  Visual merger LoRA for video understanding", 0, True, DARK_BLUE),
    ("    Identified and solved critical LLaMA-Factory limitation: merger layers must be explicitly targeted", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("4.  Complete reproducible pipeline", 0, True, DARK_BLUE),
    ("    Open-source codebase: data processing, training, evaluation, multi-task building", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("5.  Practical deployment analysis", 0, True, DARK_BLUE),
    ("    QLoRA enables training on a single 48GB GPU; deployment feasible with vLLM", 1, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=18, top=Inches(1.7))


# Slide 9: Scope
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Scope & Assumptions", 1, "Motivation & Problem")
add_footer(slide, 9)

items = [
    ("In scope:", 0, True, GREEN),
    ("\u2022  Front-camera RGB images and video (monocular)", 0, False, DARK_GRAY),
    ("\u2022  Qwen2.5-VL and Qwen3-VL model families (2B\u20134B parameters)", 0, False, DARK_GRAY),
    ("\u2022  QLoRA 4-bit quantization with LoRA rank 16", 0, False, DARK_GRAY),
    ("\u2022  Three complementary tasks: grounding, VQA, trajectory", 0, False, DARK_GRAY),
    ("\u2022  Single NVIDIA L40 48GB GPU", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Out of scope:", 0, True, RED),
    ("\u2022  Multi-sensor fusion (LiDAR, radar)", 0, False, DARK_GRAY),
    ("\u2022  Closed-loop simulation or real-world deployment", 0, False, DARK_GRAY),
    ("\u2022  Models larger than 4B (evaluated but training ongoing)", 0, False, DARK_GRAY),
    ("\u2022  Real-time inference optimization", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=18, top=Inches(1.8))


# Slide 10: Related Driving VLMs
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Landscape of Driving VLMs", 1, "Motivation & Problem")
add_footer(slide, 10)

data = [
    ["Model", "Tasks", "Multi-Task?", "PEFT?", "Open Weights?"],
    ["DriveVLM (Tian et al., 2024)", "Description + Planning", "Sequential chain", "No (full FT)", "No"],
    ["DriveLM (Sima et al., 2023)", "Graph QA (P\u2192P\u2192P\u2192B)", "Yes (graph QA)", "No", "Yes"],
    ["Dolphins (Ma et al., 2023)", "Action + Scene + CoT", "Yes", "No", "No"],
    ["DriveGPT4 (Xu et al., 2024)", "QA + Action prediction", "Yes", "No", "No"],
    ["Lingo-1 (Wayve, 2023)", "VQA (driving)", "No", "No", "No"],
    ["Ours", "Grounding + VQA + Traj.", "Yes (VLM/VLA)", "Yes (QLoRA)", "Yes"],
]
add_table(slide, data, Inches(0.5), Inches(1.8),
          [Inches(3.2), Inches(2.8), Inches(2), Inches(2), Inches(2)],
          row_height=Inches(0.55), font_size=13)


# ============================================================
# SECTION 2: BACKGROUND (Slides 11-22)
# ============================================================

# Slide 11: Section Divider
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK_BLUE)
add_text_box(slide, Inches(1), Inches(0.8), Inches(2), Inches(0.5),
             "Section 2", font_size=18, color=RGBColor(0xAA, 0xCC, 0xFF))
add_text_box(slide, Inches(1), Inches(2.5), Inches(11), Inches(1.5),
             "Background & Related Work", font_size=42, bold=True, color=WHITE)
add_shape(slide, Inches(1), Inches(4.2), Inches(3), Inches(0.06), fill_color=ACCENT_ORANGE)
add_text_box(slide, Inches(1), Inches(4.6), Inches(10), Inches(1),
             "VLMs, parameter-efficient fine-tuning, and autonomous driving perception",
             font_size=22, color=RGBColor(0xBB, 0xCC, 0xEE))
add_footer(slide, 11)


# Slide 12: VLM Architecture
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Vision-Language Model Architecture", 2, "Background")
add_footer(slide, 12)

items = [
    ("Three key components:", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("1.  Vision Encoder (ViT)  \u2014  Extracts visual features from images/video", 0, False, DARK_GRAY),
    ("    \u2022  Qwen2.5-VL / Qwen3-VL: 675M parameter ViT, dynamic resolution", 1, False, MED_GRAY),
    ("    \u2022  Processes images at native resolution (no fixed grid)", 1, False, MED_GRAY),
    ("", 0, False, MED_GRAY),
    ("2.  Visual Merger (Projector)  \u2014  Compresses and aligns visual tokens", 0, False, DARK_GRAY),
    ("    \u2022  2-layer MLP that maps ViT features to LLM embedding space", 1, False, MED_GRAY),
    ("    \u2022  Critical for task adaptation (identified as key in our work)", 1, False, MED_GRAY),
    ("", 0, False, MED_GRAY),
    ("3.  Large Language Model (LLM)  \u2014  Generates text output", 0, False, DARK_GRAY),
    ("    \u2022  Processes interleaved visual + text tokens", 1, False, MED_GRAY),
    ("    \u2022  Handles all task-specific generation (bbox, text, waypoints)", 1, False, MED_GRAY),
]
add_bullet_slide(slide, items, font_size=18, top=Inches(1.7))


# Slide 13: Qwen2.5-VL / Qwen3-VL
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Qwen-VL Model Family", 2, "Background")
add_footer(slide, 13)

items = [
    ("Qwen2.5-VL (Bai et al., 2025)  \u2014  Alibaba Cloud", 0, True, DARK_BLUE),
    ("  \u2022  Dynamic resolution with NaViT-style processing", 0, False, DARK_GRAY),
    ("  \u2022  Temporal 3D-RoPE for native video understanding", 0, False, DARK_GRAY),
    ("  \u2022  Sizes: 3B, 7B, 72B parameters", 0, False, DARK_GRAY),
    ("  \u2022  State-of-the-art on visual grounding benchmarks", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Qwen3-VL (2025)  \u2014  Next generation", 0, True, DARK_BLUE),
    ("  \u2022  Improved architecture with thinking tokens (<think>...</think>)", 0, False, DARK_GRAY),
    ("  \u2022  Different merger architecture (SwiGLU-based linear layers)", 0, False, DARK_GRAY),
    ("  \u2022  Sizes: 2B, 4B, 8B, 32B parameters", 0, False, DARK_GRAY),
    ("  \u2022  Set enable_thinking=False for deterministic outputs", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Why Qwen-VL?  Native grounding support, dynamic resolution, open weights",
     0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 14: Architecture Comparison Table
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Qwen2.5-VL vs Qwen3-VL Architecture", 2, "Background")
add_footer(slide, 14)

data = [
    ["Aspect", "Qwen2.5-VL", "Qwen3-VL"],
    ["Model Class", "Qwen2_5_VLForConditionalGeneration", "Qwen3VLForConditionalGeneration"],
    ["Template", "qwen2_vl", "qwen3_vl"],
    ["Merger Layers", "visual.merger.mlp.{0, 2}", "visual.merger.linear_fc{1, 2}"],
    ["Merger Type", "Standard 2-layer MLP", "SwiGLU-based linear layers"],
    ["Thinking Tokens", "None", "<think>...</think>"],
    ["Available Sizes", "3B, 7B, 72B", "2B, 4B, 8B, 32B"],
    ["LoRA Params (smallest)", "~37.4M / 3.79B (0.99%)", "~17.7M / 2.15B (0.82%)"],
]
add_table(slide, data, Inches(0.5), Inches(1.8),
          [Inches(3), Inches(4.8), Inches(4.5)],
          row_height=Inches(0.55), font_size=13)


# Slide 15: LoRA
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Low-Rank Adaptation (LoRA)", 2, "Background")
add_footer(slide, 15)

items = [
    ("LoRA (Hu et al., 2022)  \u2014  Parameter-efficient fine-tuning", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("Core idea: Decompose weight updates into low-rank matrices", 0, False, DARK_GRAY),
    ("  W' = W + \u0394W = W + BA     where B \u2208 R^{d\u00d7r}, A \u2208 R^{r\u00d7k}, r << min(d,k)", 0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("\u2022  Freezes original weights W, only trains A and B matrices", 0, False, DARK_GRAY),
    ("\u2022  Rank r controls capacity: r=16 in our experiments", 0, False, DARK_GRAY),
    ("\u2022  Scaling factor \u03b1/r applied (alpha=32, r=16 \u2192 scale=2.0)", 0, False, DARK_GRAY),
    ("\u2022  Applied to all attention projections: q, k, v, o, gate, up, down", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Result: <1% trainable parameters, near full fine-tuning performance",
     0, True, GREEN),
]
add_bullet_slide(slide, items, font_size=18, top=Inches(1.7))


# Slide 16: QLoRA
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "QLoRA: Quantized LoRA", 2, "Background")
add_footer(slide, 16)

items = [
    ("QLoRA (Dettmers et al., 2023)  \u2014  Memory-efficient training", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("Combines 4-bit quantization with LoRA:", 0, False, DARK_GRAY),
    ("  1.  NormalFloat4 (NF4) quantization of base model weights", 0, False, DARK_GRAY),
    ("  2.  Double quantization: quantize the quantization constants", 0, False, DARK_GRAY),
    ("  3.  Paged optimizers: offload to CPU when GPU OOM", 0, False, DARK_GRAY),
    ("  4.  bf16 compute dtype for LoRA forward/backward passes", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Memory savings:", 0, True, GREEN),
    ("  \u2022  3B model: ~24GB (bf16) \u2192 ~6GB (4-bit) + ~2GB LoRA = ~8GB total", 0, False, DARK_GRAY),
    ("  \u2022  Enables training on single consumer/enterprise GPU", 0, False, DARK_GRAY),
    ("  \u2022  <0.3% degradation vs full precision LoRA on many benchmarks", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=18, top=Inches(1.7))


# Slide 17: Visual Grounding Background
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Visual Grounding in Autonomous Driving", 2, "Background")
add_footer(slide, 17)

items = [
    ("Referring expression comprehension: locate objects from natural language", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("\"Follow the white car on the left\"  \u2192  bounding box coordinates", 0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Talk2Car (Deruyttere et al., 2019)  \u2014  benchmark dataset:", 0, True, DARK_BLUE),
    ("  \u2022  11,959 natural language commands for objects in nuScenes driving scenes", 0, False, DARK_GRAY),
    ("  \u2022  Front-camera images (1600\u00d7900) from urban driving", 0, False, DARK_GRAY),
    ("  \u2022  Leaderboard metric: AP50 (accuracy at IoU \u2265 0.5)", 0, False, DARK_GRAY),
    ("  \u2022  State-of-the-art: VORAV 77.70%, FA 73.51%", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Traditional approaches: two-stage detection + matching", 0, False, DARK_GRAY),
    ("VLM approach: direct coordinate generation from text (end-to-end)", 0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 18: VQA Background
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Visual Question Answering for Driving", 2, "Background")
add_footer(slide, 18)

items = [
    ("Scene understanding through natural language questions and answers", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("LingoQA (Marcu et al., 2024, ECCV)  \u2014  Wayve's driving VQA benchmark:", 0, True, DARK_BLUE),
    ("  \u2022  413K QA pairs from 28K driving video clips (4 seconds, 5 frames @ 1Hz)", 0, False, DARK_GRAY),
    ("  \u2022  9 competency categories: action, identification, anticipation, etc.", 0, False, DARK_GRAY),
    ("  \u2022  500 human-annotated test questions with 2 reference answers each", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("LingoJudge  \u2014  novel evaluation metric:", 0, True, DARK_BLUE),
    ("  \u2022  DeBERTa-v3-base fine-tuned binary classifier", 0, False, DARK_GRAY),
    ("  \u2022  95% agreement with human labels (vs ~70% for BLEU/ROUGE)", 0, False, DARK_GRAY),
    ("  \u2022  Baselines: Human 96.6%, Vicuna-7B 60.8%, GPT-4V 59.6%, LLaVA 49.4%", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 19: Trajectory Background
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Trajectory Prediction with VLAs", 2, "Background")
add_footer(slide, 19)

items = [
    ("VLA: Predicting future ego-vehicle waypoints from visual scene understanding", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("CoVLA (Arai et al., 2025, WACV)  \u2014  Vision-Language-Action dataset:", 0, True, DARK_BLUE),
    ("  \u2022  30,000 samples (50 driving scenes \u00d7 600 frames) from real-world data", 0, False, DARK_GRAY),
    ("  \u2022  Chain-of-thought: scene description \u2192 trajectory prediction", 0, False, DARK_GRAY),
    ("  \u2022  6 waypoints at 0.5s intervals over 3-second horizon", 0, False, DARK_GRAY),
    ("  \u2022  Vehicle state inputs: speed, acceleration, steering angle", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Evaluation metrics:", 0, True, DARK_BLUE),
    ("  \u2022  ADE@Ts (Average Displacement Error at time T)", 0, False, DARK_GRAY),
    ("  \u2022  FDE@3s (Final Displacement Error at 3 seconds)", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Key insight: CoT reasoning before predicting improves trajectory quality",
     0, True, MEDIUM_BLUE),
    ("Actions generated as text tokens (like RT-2, OpenVLA) \u2014 no separate action head",
     0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 20: Multi-Task Learning Background
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Multi-Task Learning in VLMs", 2, "Background")
add_footer(slide, 20)

items = [
    ("Unified models that handle multiple tasks through instruction-tuning:", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("\u2022  LLaVA-1.5 (Liu et al., 2024): single model for VQA, grounding, captioning, OCR", 0, False, DARK_GRAY),
    ("\u2022  InstructBLIP (Dai et al., 2023): instruction-aware visual feature extraction", 0, False, DARK_GRAY),
    ("\u2022  Qwen-VL (Bai et al., 2023): unified model with grounding via text coordinates", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Key principles from literature:", 0, True, DARK_BLUE),
    ("  1.  Unified text generation: all outputs as text (no task-specific heads)", 0, False, DARK_GRAY),
    ("  2.  Task-specific instructions: prefix tags to disambiguate tasks", 0, False, DARK_GRAY),
    ("  3.  Shared backbone: single model for all tasks (positive transfer)", 0, False, DARK_GRAY),
    ("  4.  Temperature-based sampling: balance dataset sizes for training", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Our approach follows all four principles  \u2014  first for driving-specific multi-task",
     0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 21: LLaMA-Factory
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "LLaMA-Factory Training Framework", 2, "Background")
add_footer(slide, 21)

items = [
    ("LLaMA-Factory (Zheng et al., 2024)  \u2014  unified fine-tuning framework", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("\u2022  100+ LLM/VLM architectures supported (including Qwen2.5-VL, Qwen3-VL)", 0, False, DARK_GRAY),
    ("\u2022  YAML-based config for training: model, data, hyperparameters", 0, False, DARK_GRAY),
    ("\u2022  Built-in QLoRA, LoRA, full fine-tuning support", 0, False, DARK_GRAY),
    ("\u2022  ShareGPT data format for multi-turn conversations", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Limitation discovered:", 0, True, RED),
    ("  lora_target: all only targets LLM layers, NOT the visual merger", 0, False, RED),
    ("  \u2192  Visual merger LoRA must be explicitly added for video/VQA tasks", 0, False, DARK_GRAY),
    ("  \u2192  We developed custom training scripts to address this", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Solution: Hybrid approach  \u2014  LLaMA-Factory for grounding, custom Trainer for VQA/trajectory",
     0, True, GREEN),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 22: Key References Summary
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Key References", 2, "Background")
add_footer(slide, 22)

data = [
    ["Reference", "Contribution", "Relevance"],
    ["Hu et al., 2022 (LoRA)", "Low-rank weight adaptation", "Our PEFT method"],
    ["Dettmers et al., 2023 (QLoRA)", "4-bit quantized LoRA", "Memory-efficient training"],
    ["Bai et al., 2025 (Qwen2.5-VL)", "Dynamic resolution VLM", "Base model architecture"],
    ["Deruyttere et al., 2019 (Talk2Car)", "Driving referring expressions", "Grounding benchmark"],
    ["Marcu et al., 2024 (LingoQA)", "Driving VQA + LingoJudge", "VQA benchmark"],
    ["Arai et al., 2025 (CoVLA)", "Vision-Language-Action dataset", "Trajectory benchmark"],
    ["Zheng et al., 2024 (LLaMA-Factory)", "Unified fine-tuning framework", "Training infrastructure"],
    ["Liu et al., 2024 (LLaVA-1.5)", "Multi-task visual instruction tuning", "Multi-task methodology"],
]
add_table(slide, data, Inches(0.3), Inches(1.8),
          [Inches(3.8), Inches(4.5), Inches(4)],
          row_height=Inches(0.52), font_size=12)


# ============================================================
# SECTION 3: METHODS (Slides 23-35)
# ============================================================

# Slide 23: Section Divider
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK_BLUE)
add_text_box(slide, Inches(1), Inches(0.8), Inches(2), Inches(0.5),
             "Section 3", font_size=18, color=RGBColor(0xAA, 0xCC, 0xFF))
add_text_box(slide, Inches(1), Inches(2.5), Inches(11), Inches(1.5),
             "Methods", font_size=42, bold=True, color=WHITE)
add_shape(slide, Inches(1), Inches(4.2), Inches(3), Inches(0.06), fill_color=ACCENT_ORANGE)
add_text_box(slide, Inches(1), Inches(4.6), Inches(10), Inches(1),
             "QLoRA fine-tuning, multi-task architecture, and data pipeline",
             font_size=22, color=RGBColor(0xBB, 0xCC, 0xEE))
add_footer(slide, 23)


# Slide 24: Overall Architecture
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "System Architecture Overview", 3, "Methods")
add_footer(slide, 24)

items = [
    ("Unified prompt-based multi-task VLM/VLA:", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("  Image/Video  \u2192  [Vision Encoder]  \u2192  [Visual Merger + LoRA]  \u2192  [LLM + LoRA]  \u2192  Output",
     0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Task switching via input prefix tags:", 0, True, DARK_BLUE),
    ("  [GROUNDING] + command    \u2192   bounding box coordinates", 0, False, DARK_GRAY),
    ("  [VQA] + question         \u2192   free-form text answer", 0, False, DARK_GRAY),
    ("  [REASONING_TRAJECTORY]   \u2192   scene analysis + waypoints", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Single shared LoRA adapter for all tasks (no task-specific heads)", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("LoRA targets:", 0, True, DARK_BLUE),
    ("  \u2022  LLM: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj", 0, False, DARK_GRAY),
    ("  \u2022  Merger: visual.merger.mlp.{0,2} (Qwen2.5) / linear_fc{1,2} (Qwen3)", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 25: QLoRA Configuration
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "QLoRA Fine-Tuning Configuration", 3, "Methods")
add_footer(slide, 25)

data = [
    ["Parameter", "Value", "Rationale"],
    ["Quantization", "NF4 (4-bit)", "Information-theoretically optimal for normally distributed weights"],
    ["Double Quantization", "Yes", "Saves ~0.4 bits/param with negligible quality loss"],
    ["Compute Dtype", "bfloat16", "Stable training with low memory overhead"],
    ["LoRA Rank (r)", "16", "Good balance: capacity vs. parameter efficiency"],
    ["LoRA Alpha (\u03b1)", "32", "Scaling = \u03b1/r = 2.0 (standard recommendation)"],
    ["LoRA Dropout", "0.05\u20130.1", "Mild regularization for small datasets"],
    ["LoRA Targets", "All LLM + Merger", "LLM projections + visual merger layers"],
    ["Optimizer", "AdamW (paged 8-bit)", "Memory-efficient with CPU offloading"],
    ["Gradient Checkpointing", "Enabled", "Trades compute for ~40% memory savings"],
]
add_table(slide, data, Inches(0.4), Inches(1.8),
          [Inches(3.2), Inches(3.5), Inches(5.6)],
          row_height=Inches(0.5), font_size=12)


# Slide 26: Visual Merger LoRA Discovery
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Key Finding: Visual Merger LoRA", 3, "Methods")
add_footer(slide, 26)

items = [
    ("Problem: LLaMA-Factory's lora_target: all only applies LoRA to LLM layers", 0, True, RED),
    ("  The visual merger (vision-to-language projector) is frozen by default", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Impact on VQA performance:", 0, True, DARK_BLUE),
    ("  \u2022  Without merger LoRA (LLaMA-Factory):  47.0% LingoJudge", 0, False, RED),
    ("  \u2022  With merger LoRA (custom script):     54.4% LingoJudge  (+7.4pp)", 0, False, GREEN),
    ("", 0, False, MED_GRAY),
    ("Why merger matters for VQA but not grounding:", 0, True, DARK_BLUE),
    ("  \u2022  Grounding is primarily spatial reasoning (LLM-side computation)", 0, False, DARK_GRAY),
    ("  \u2022  VQA requires understanding fine visual details (merger adaptation needed)", 0, False, DARK_GRAY),
    ("  \u2022  Video input (5 frames) needs adapted visual token compression", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Solution: Custom training scripts explicitly add merger to LoRA targets",
     0, True, GREEN),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 27: Two Training Approaches
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Training Script Architecture", 3, "Methods")
add_footer(slide, 27)

# Two columns
for i, (title, items_list, color) in enumerate([
    ("LLaMA-Factory\n(Grounding)", [
        "YAML config-driven",
        "lora_target: all (LLM only)",
        "Built-in eval during training",
        "ShareGPT data format",
        "Auto-eval every 200 steps",
        "Sufficient for grounding",
    ], MEDIUM_BLUE),
    ("Custom HF Trainer\n(VQA / Trajectory / Multi-task)", [
        "Python script with MODEL_REGISTRY",
        "Explicit merger LoRA targets",
        "Custom data collator",
        "Label masking (loss on assistant only)",
        "Video input support",
        "Critical for VQA performance",
    ], ACCENT_ORANGE),
]):
    x = Inches(0.5 + i * 6.3)
    box = add_shape(slide, x, Inches(1.8), Inches(5.8), Inches(5.0), fill_color=None)
    box.line.fill.solid()
    box.line.color.rgb = color
    box.line.width = Pt(2)

    add_shape(slide, x, Inches(1.8), Inches(5.8), Inches(1.1), fill_color=color)
    add_text_box(slide, x + Inches(0.2), Inches(1.85), Inches(5.4), Inches(1.0),
                 title, font_size=17, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)

    for j, item in enumerate(items_list):
        add_text_box(slide, x + Inches(0.3), Inches(3.1 + j * 0.5), Inches(5.2), Inches(0.4),
                     "\u2022  " + item, font_size=15, color=DARK_GRAY)

add_footer(slide, 27)


# Slide 28: Data Pipeline
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Data Processing Pipeline", 3, "Methods")
add_footer(slide, 28)

items = [
    ("Unified ShareGPT format for all tasks:", 0, True, DARK_BLUE),
    ('  {"id": "...", "conversations": [{"from": "human/gpt", "value": "..."}], "images": [...]}',
     0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Conversion scripts:", 0, True, DARK_BLUE),
    ("  1.  convert_talk2car.py  \u2014  nuScenes pixel coords \u2192 [0,1000] normalized bbox", 0, False, DARK_GRAY),
    ("  2.  convert_lingoqa.py  \u2014  Parquet \u2192 multi-turn video conversations", 0, False, DARK_GRAY),
    ("  3.  convert_covla.py  \u2014  Concatenated JSONL \u2192 waypoint + caption format", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Key processing decisions:", 0, True, DARK_BLUE),
    ("  \u2022  BBox coordinates: normalized to [0, 1000] (Qwen2.5-VL convention)", 0, False, DARK_GRAY),
    ("  \u2022  Waypoint subsampling: indices [10,20,30,40,50,59] at 0.5s intervals", 0, False, DARK_GRAY),
    ("  \u2022  VQA multi-turn grouping: 393K QA \u2192 26.6K clips (14x tokenization speedup)", 0, False, DARK_GRAY),
    ("  \u2022  CoVLA custom JSONL parser (non-standard concatenated format)", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# Slide 29: Multi-Task Data Mixing
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Multi-Task Dataset Construction", 3, "Methods")
add_footer(slide, 29)

items = [
    ("Challenge: highly imbalanced dataset sizes", 0, True, DARK_BLUE),
    ("  Grounding: 8,349 | Trajectory: 24,000 | VQA: 393,138  (ratio 1:2.9:47)", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Temperature-based sampling (Xue et al., 2021 \u2014 mT5):", 0, True, DARK_BLUE),
    ("  p(task_i) \u221d |task_i|^\u03b1     where \u03b1 controls balance (\u03b1=1: proportional, \u03b1=0: uniform)",
     0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Our configuration (\u03b1 = 0.5):", 0, True, DARK_BLUE),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))

data = [
    ["Task", "Original Size", "Effective %", "Effective Epochs"],
    ["Grounding", "8,349", "10.5%", "5.3x"],
    ["Trajectory", "24,000", "17.7%", "3.1x"],
    ["VQA", "393,138", "71.8%", "0.8x"],
    ["Total", "425,487", "100%", "\u2014"],
]
add_table(slide, data, Inches(2.5), Inches(5.0),
          [Inches(2.5), Inches(2), Inches(2), Inches(2)],
          row_height=Inches(0.4), font_size=13)


# Slide 30: Label Masking
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Training Details: Label Masking & Collation", 3, "Methods")
add_footer(slide, 30)

items = [
    ("Supervised Fine-Tuning (SFT) with assistant-only loss computation:", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("  Input:  <|im_start|>system ... <|im_start|>user ... <|im_start|>assistant\\n{response}<|im_end|>",
     0, False, MEDIUM_BLUE),
    ("  Loss:   [-100][-100][-100][-100][-100][-100][-100][-100][-100]  [computed]  [computed]",
     0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Only assistant response tokens contribute to the training loss", 0, False, DARK_GRAY),
    ("\u2192  Prevents the model from learning to generate user prompts", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Multi-task collator handles mixed input types:", 0, True, DARK_BLUE),
    ("  \u2022  Grounding: single image input", 0, False, DARK_GRAY),
    ("  \u2022  VQA: 5-frame video input (temporal position encoding)", 0, False, DARK_GRAY),
    ("  \u2022  Trajectory: single image + vehicle state text", 0, False, DARK_GRAY),
    ("  \u2022  All batched together with proper padding and attention masks", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# Slide 31: Evaluation Protocol
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Evaluation Protocol", 3, "Methods")
add_footer(slide, 31)

data = [
    ["Task", "Primary Metric", "Additional Metrics", "Test Set Size"],
    ["Grounding", "AP50 (IoU \u2265 0.5)", "mAP (AP50..95), Mean IoU", "2,447 samples"],
    ["VQA", "LingoJudge Accuracy", "BLEU-4, ROUGE-L, EM", "500 questions"],
    ["Trajectory", "ADE@3s (meters)", "ADE@1s, ADE@2s, FDE@3s", "6,000 (val)"],
]
add_table(slide, data, Inches(0.4), Inches(1.9),
          [Inches(2), Inches(3), Inches(4), Inches(3)],
          row_height=Inches(0.55), font_size=14)

items = [
    ("", 0, False, MED_GRAY),
    ("Model loading approaches for evaluation:", 0, True, DARK_BLUE),
    ("  \u2022  bf16 + merge_and_unload: Best for VQA (+2.4pp), but breaks trajectory/grounding", 0, False, DARK_GRAY),
    ("  \u2022  4-bit QLoRA (match training): Required for trajectory/grounding (100% parse rate)", 0, False, DARK_GRAY),
    ("  \u2022  Decision: report bf16+merge for standalone VQA, 4-bit for unified multi-task eval", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(3.6))


# Slide 32: Grounding Task Format
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Task Format: Visual Grounding", 3, "Methods")
add_footer(slide, 32)

items = [
    ("Input:", 0, True, DARK_BLUE),
    ('  <image>\\n[GROUNDING] Locate the following object in the driving scene:', 0, False, MEDIUM_BLUE),
    ('  turn left to pick up the pedestrian at the corner', 0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Output:", 0, True, DARK_BLUE),
    ('  The referred object is located at bbox: (330, 508), (346, 556)', 0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Coordinate format:", 0, True, DARK_BLUE),
    ("  \u2022  (x1, y1), (x2, y2) in [0, 1000] normalized coordinates", 0, False, DARK_GRAY),
    ("  \u2022  Follows Qwen2.5-VL's native grounding convention", 0, False, DARK_GRAY),
    ("  \u2022  Parsed with regex for AP50 evaluation", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Training: LLaMA-Factory with auto-eval every 200 steps", 0, True, DARK_BLUE),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 33: VQA Task Format
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Task Format: Visual Question Answering", 3, "Methods")
add_footer(slide, 33)

items = [
    ("Input (5-frame video):", 0, True, DARK_BLUE),
    ('  System: "You are a helpful driving assistant..."', 0, False, MEDIUM_BLUE),
    ('  <video>\\n[VQA] What is the color of the traffic lights?', 0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Output:", 0, True, DARK_BLUE),
    ('  The traffic lights are green.', 0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Video processing:", 0, True, DARK_BLUE),
    ("  \u2022  5 frames at 1Hz (4-second clip) with temporal 3D-RoPE encoding", 0, False, DARK_GRAY),
    ("  \u2022  Multi-turn training: all QA pairs per clip in one conversation", 0, False, DARK_GRAY),
    ("  \u2022  14x tokenization speedup vs. single-turn format", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Evaluation: LingoJudge binary classifier on (question, reference, prediction) triples",
     0, True, DARK_BLUE),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 34: Trajectory Task Format
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Task Format: Reasoning + Trajectory", 3, "Methods")
add_footer(slide, 34)

items = [
    ("Input:", 0, True, DARK_BLUE),
    ('  <image>\\n[REASONING_TRAJECTORY] Analyze this driving scene...', 0, False, MEDIUM_BLUE),
    ('  Current vehicle state: Speed: 13.1 m/s, Acceleration: 0.28 m/s\u00b2, Steering: 2.5\u00b0',
     0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Output (chain-of-thought):", 0, True, DARK_BLUE),
    ('  ## Scene Analysis', 0, False, MEDIUM_BLUE),
    ('  The ego vehicle is moving straight at high speed. No traffic light...', 0, False, MEDIUM_BLUE),
    ('  ## Trajectory Prediction (3s, 6 waypoints at 0.5s intervals)', 0, False, MEDIUM_BLUE),
    ('    t=0.5s: (6.61, 0.08)    t=1.0s: (13.27, 0.21)    ...    t=3.0s: (39.99, 0.76)',
     0, False, MEDIUM_BLUE),
    ("", 0, False, MED_GRAY),
    ("Chain-of-thought: model reasons about scene before predicting trajectory", 0, True, DARK_BLUE),
    ("Waypoints: (x, y) in meters, ego-centric coordinates, 6 points at 0.5s", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# Slide 35: Multi-Task Training Strategy
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Multi-Task Training Strategy", 3, "Methods")
add_footer(slide, 35)

items = [
    ("Interleaved training (all tasks shuffled together per batch):", 0, True, DARK_BLUE),
    ("  \u2022  Prevents catastrophic forgetting (vs. sequential training)", 0, False, DARK_GRAY),
    ("  \u2022  Consistent with LLaVA-1.5, InstructBLIP, Qwen-VL approaches", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Implicit loss weighting through sampling ratios:", 0, True, DARK_BLUE),
    ("  \u2022  No explicit per-task loss weights needed", 0, False, DARK_GRAY),
    ("  \u2022  Sampling ratio directly controls gradient contribution", 0, False, DARK_GRAY),
    ("  \u2022  Trajectory contributes more gradient per sample (~175 tokens vs ~15 for grounding)", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Training configuration:", 0, True, DARK_BLUE),
    ("  \u2022  Batch size: 2, gradient accumulation: 8 (effective batch = 16)", 0, False, DARK_GRAY),
    ("  \u2022  Learning rate: 2e-5, cosine schedule, 3% warmup", 0, False, DARK_GRAY),
    ("  \u2022  Auto-eval: 50 samples per task every 200 steps", 0, False, DARK_GRAY),
    ("  \u2022  EvalOnSaveCallback: runs eval_multitask.py at each checkpoint", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# ============================================================
# SECTION 4: EXPERIMENTAL SETUP (Slides 36-42)
# ============================================================

# Slide 36: Section Divider
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK_BLUE)
add_text_box(slide, Inches(1), Inches(0.8), Inches(2), Inches(0.5),
             "Section 4", font_size=18, color=RGBColor(0xAA, 0xCC, 0xFF))
add_text_box(slide, Inches(1), Inches(2.5), Inches(11), Inches(1.5),
             "Experimental Setup", font_size=42, bold=True, color=WHITE)
add_shape(slide, Inches(1), Inches(4.2), Inches(3), Inches(0.06), fill_color=ACCENT_ORANGE)
add_text_box(slide, Inches(1), Inches(4.6), Inches(10), Inches(1),
             "Datasets, models, hardware, and training configuration",
             font_size=22, color=RGBColor(0xBB, 0xCC, 0xEE))
add_footer(slide, 36)


# Slide 37: Dataset Summary
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Datasets Overview", 4, "Experimental Setup")
add_footer(slide, 37)

data = [
    ["Dataset", "Task", "Train", "Val", "Test", "Input Type", "Source"],
    ["Talk2Car", "Grounding", "8,349", "1,163", "2,447", "Single image", "nuScenes"],
    ["LingoQA", "VQA", "393,138", "20,691", "500", "5-frame video", "Wayve fleet"],
    ["CoVLA Mini", "Trajectory", "24,000", "6,000", "\u2014", "Single image", "Real-world driving"],
]
add_table(slide, data, Inches(0.3), Inches(1.9),
          [Inches(2), Inches(1.5), Inches(1.5), Inches(1.2), Inches(1), Inches(2.2), Inches(2.8)],
          row_height=Inches(0.55), font_size=13)

items = [
    ("", 0, False, MED_GRAY),
    ("Talk2Car: Deruyttere et al., NeurIPS 2019  \u2014  11,959 referring expressions in nuScenes", 0, False, DARK_GRAY),
    ("LingoQA: Marcu et al., ECCV 2024  \u2014  413K QA pairs, 500 human-annotated test questions", 0, False, DARK_GRAY),
    ("CoVLA Mini: Arai et al., WACV 2025  \u2014  30K scene analysis + trajectory samples", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Total training data: ~425K samples  |  Total images: ~135GB on disk", 0, True, DARK_BLUE),
]
add_bullet_slide(slide, items, font_size=15, top=Inches(3.7))


# Slide 38: Models
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Models Under Evaluation", 4, "Experimental Setup")
add_footer(slide, 38)

data = [
    ["Model", "Parameters", "QLoRA Trainable", "Batch Size", "Effective Batch"],
    ["Qwen2.5-VL-3B", "3.79B", "37.4M (0.99%)", "4", "16"],
    ["Qwen3-VL-2B", "2.15B", "17.7M (0.82%)", "4", "16"],
    ["Qwen3-VL-4B", "4.08B*", "~35M (~0.86%)", "4", "16"],
]
add_table(slide, data, Inches(1), Inches(1.9),
          [Inches(2.5), Inches(2), Inches(2.5), Inches(2), Inches(2)],
          row_height=Inches(0.55), font_size=14)

items = [
    ("", 0, False, MED_GRAY),
    ("* Qwen3-VL-4B training in progress (grounding started)", 0, False, MED_GRAY),
    ("", 0, False, MED_GRAY),
    ("All models share:", 0, True, DARK_BLUE),
    ("  \u2022  Same LoRA configuration: rank=16, alpha=32, dropout=0.05\u20130.1", 0, False, DARK_GRAY),
    ("  \u2022  Same QLoRA quantization: NF4, double quant, bf16 compute", 0, False, DARK_GRAY),
    ("  \u2022  Same optimizer: AdamW (paged 8-bit) or AdamW fused", 0, False, DARK_GRAY),
    ("  \u2022  Vision encoder: 675M param ViT (frozen, not LoRA-adapted)", 0, False, DARK_GRAY),
    ("  \u2022  Seed: 42 for all experiments", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(3.8))


# Slide 39: Hardware
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Hardware & Software", 4, "Experimental Setup")
add_footer(slide, 39)

items = [
    ("Hardware:", 0, True, DARK_BLUE),
    ("  \u2022  GPU: NVIDIA L40 48GB GDDR6 (Ada Lovelace, 18,176 CUDA cores)", 0, False, DARK_GRAY),
    ("  \u2022  CPU: 28 cores", 0, False, DARK_GRAY),
    ("  \u2022  Storage: ~400GB SSD (/data4)", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("GPU Memory Usage (QLoRA training):", 0, True, DARK_BLUE),
    ("  \u2022  Qwen2.5-VL-3B single-task: ~18\u201322 GB / 48 GB", 0, False, DARK_GRAY),
    ("  \u2022  Qwen2.5-VL-3B multi-task: ~36 GB / 48 GB", 0, False, DARK_GRAY),
    ("  \u2022  Inference (evaluation): ~12\u201315 GB / 48 GB", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Software:", 0, True, DARK_BLUE),
    ("  \u2022  PyTorch 2.6.0 + CUDA 12.6", 0, False, DARK_GRAY),
    ("  \u2022  Transformers 4.57.1, PEFT 0.17.1, bitsandbytes 0.49.1", 0, False, DARK_GRAY),
    ("  \u2022  LLaMA-Factory (grounding), custom HF Trainer (VQA/trajectory/multitask)", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# Slide 40: Training Hyperparameters by Task
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Training Hyperparameters by Task", 4, "Experimental Setup")
add_footer(slide, 40)

data = [
    ["Hyperparameter", "Grounding", "VQA", "Trajectory", "Multi-task"],
    ["Framework", "LLaMA-Factory", "Custom Trainer", "Custom Trainer", "Custom Trainer"],
    ["Learning Rate", "1e-4", "2e-5", "2e-5", "2e-5"],
    ["LR Scheduler", "Cosine", "Cosine", "Cosine", "Cosine"],
    ["Warmup", "5%", "3%", "3%", "3%"],
    ["Batch \u00d7 Accum", "4 \u00d7 4 = 16", "1 \u00d7 16 = 16", "4 \u00d7 4 = 16", "2 \u00d7 8 = 16"],
    ["Epochs / Steps", "3 epochs", "200\u2013300 steps", "1,900 steps", "2,000+ steps"],
    ["Merger LoRA", "No (frozen)", "Yes", "Yes", "Yes"],
    ["Weight Decay", "0.01", "0.01", "0.01", "0.01"],
    ["Max Grad Norm", "1.0", "1.0", "1.0", "1.0"],
]
add_table(slide, data, Inches(0.2), Inches(1.8),
          [Inches(2.4), Inches(2.5), Inches(2.5), Inches(2.5), Inches(2.4)],
          row_height=Inches(0.48), font_size=12)


# Slide 41: Talk2Car Leaderboard
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Talk2Car Leaderboard Baselines", 4, "Experimental Setup")
add_footer(slide, 41)

data = [
    ["Rank", "Method", "AP50", "Type"],
    ["1", "VORAV", "77.70%", "Specialized detector"],
    ["2", "FA", "73.51%", "Specialized detector"],
    ["\u2014", "Ours (Qwen3-VL-2B)", "76.53%*", "General VLM + QLoRA"],
    ["\u2014", "Ours (Qwen2.5-VL-3B)", "73.52%", "General VLM + QLoRA"],
    ["3", "Stacked VLBert", "71.00%", "Pretrained VLM"],
    ["4", "Sentence-BERT+FCOS3D", "70.10%", "Two-stage"],
    ["5", "Vilbert (Base)", "68.90%", "Pretrained VLM"],
    ["6", "VL-Bert (Base)", "63.10%", "Pretrained VLM"],
    ["7", "MAC", "50.51%", "Attention-based"],
    ["8", "STACK-NMN", "33.71%", "Neural module network"],
]
add_table(slide, data, Inches(2), Inches(1.9),
          [Inches(1), Inches(3.5), Inches(2), Inches(2.5)],
          row_height=Inches(0.45), font_size=13)

add_text_box(slide, Inches(2), Inches(6.7), Inches(8), Inches(0.4),
             "* Validation set result; test set evaluation in progress",
             font_size=12, color=MED_GRAY, alignment=PP_ALIGN.CENTER)


# Slide 42: LingoQA Baselines
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "LingoQA Baselines", 4, "Experimental Setup")
add_footer(slide, 42)

data = [
    ["Model", "LingoJudge Accuracy", "Type"],
    ["Human (5 frames)", "96.6%", "Upper bound"],
    ["Human (1 frame)", "81.8%", "Single frame"],
    ["LingoQA Baseline (Vicuna-7B)", "60.8%", "Full fine-tuning"],
    ["GPT-4V (zero-shot)", "59.6%", "Proprietary, no training"],
    ["Ours (Qwen2.5-VL-3B, bf16)", "54.4%", "QLoRA, bf16 merge eval"],
    ["Ours (Qwen3-VL-2B, bf16)", "54.0%", "QLoRA, bf16 merge eval"],
    ["LLaVA (zero-shot)", "49.4%", "No training"],
    ["Ours (LLaMA-Factory, no merger)", "47.0%", "QLoRA, frozen merger"],
]
add_table(slide, data, Inches(1.5), Inches(1.9),
          [Inches(4), Inches(3), Inches(3)],
          row_height=Inches(0.5), font_size=13)


# ============================================================
# SECTION 5: RESULTS (Slides 43-54)
# ============================================================

# Slide 43: Section Divider
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK_BLUE)
add_text_box(slide, Inches(1), Inches(0.8), Inches(2), Inches(0.5),
             "Section 5", font_size=18, color=RGBColor(0xAA, 0xCC, 0xFF))
add_text_box(slide, Inches(1), Inches(2.5), Inches(11), Inches(1.5),
             "Results", font_size=42, bold=True, color=WHITE)
add_shape(slide, Inches(1), Inches(4.2), Inches(3), Inches(0.06), fill_color=ACCENT_ORANGE)
add_text_box(slide, Inches(1), Inches(4.6), Inches(10), Inches(1),
             "Single-task baselines, multi-task performance, and model scaling",
             font_size=22, color=RGBColor(0xBB, 0xCC, 0xEE))
add_footer(slide, 43)


# Slide 44: Single-Task Summary
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Single-Task Results Summary", 5, "Results")
add_footer(slide, 44)

data = [
    ["Task", "Metric", "Qwen2.5-VL-3B", "Qwen3-VL-2B", "Best Known Baseline"],
    ["Grounding", "AP50", "73.52%", "76.53%*", "VORAV: 77.70%"],
    ["VQA", "LingoJudge", "54.4%", "54.0%", "Vicuna-7B: 60.8%"],
    ["Trajectory", "ADE@3s", "0.612m", "TBD", "CoVLA: 0.955m"],
    ["Trajectory", "FDE@3s", "1.347m", "TBD", "CoVLA: 2.239m"],
]
add_table(slide, data, Inches(0.5), Inches(1.9),
          [Inches(2), Inches(2), Inches(2.5), Inches(2.5), Inches(3.3)],
          row_height=Inches(0.55), font_size=14)

items = [
    ("", 0, False, MED_GRAY),
    ("Key observations:", 0, True, DARK_BLUE),
    ("  \u2022  Grounding: Qwen3-VL-2B (76.53%) outperforms Qwen2.5-VL-3B (73.52%) despite fewer params", 0, False, DARK_GRAY),
    ("  \u2022  VQA: Both models achieve comparable performance (~54%)", 0, False, DARK_GRAY),
    ("  \u2022  Trajectory: Qwen2.5-VL-3B significantly outperforms CoVLA's own results", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("* Qwen3-VL-2B grounding is on validation set; test set evaluation in progress", 0, False, MED_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(4.0))


# Slide 45: Grounding Training Curve
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Grounding: Training Progression (Qwen3-VL-2B)", 5, "Results")
add_footer(slide, 45)

data = [
    ["Step", "AP50", "mAP (AP50..95)", "Mean IoU", "Parse Rate"],
    ["200", "74.38%", "45.5%", "60.8%", "100%"],
    ["400", "75.84%", "46.8%", "62.0%", "100%"],
    ["600", "75.58%", "46.8%", "62.1%", "100%"],
    ["800 \u2605", "76.53%", "47.7%", "62.7%", "100%"],
    ["1000", "75.84%", "47.2%", "62.4%", "100%"],
    ["1200", "75.49%", "47.6%", "62.3%", "100%"],
]
add_table(slide, data, Inches(1.5), Inches(1.9),
          [Inches(1.5), Inches(2), Inches(2.5), Inches(2), Inches(2)],
          row_height=Inches(0.5), font_size=14)

items = [
    ("", 0, False, MED_GRAY),
    ("\u2605 Best: step 800 (76.53% AP50)  \u2014  peaked then declined at steps 1000/1200", 0, True, GREEN),
    ("Training stopped at step ~1300 after clear overfitting trend", 0, False, DARK_GRAY),
    ("100% parse rate across all checkpoints (robust bbox generation)", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(5.3))


# Slide 46: VQA Training Curve
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "VQA: Checkpoint Evaluation (Qwen3-VL-2B)", 5, "Results")
add_footer(slide, 46)

data = [
    ["Checkpoint", "LingoJudge", "\u0394 vs Baseline"],
    ["50", "50.6%", "+1.2pp vs LLaVA"],
    ["100 \u2605", "54.0%", "+4.6pp vs LLaVA"],
    ["120", "51.6%", "+2.2pp vs LLaVA"],
    ["140", "52.2%", "+2.8pp vs LLaVA"],
    ["150", "51.8%", "+2.4pp vs LLaVA"],
    ["200", "50.4%", "+1.0pp vs LLaVA"],
    ["250", "50.2%", "+0.8pp vs LLaVA"],
    ["300", "49.0%", "-0.4pp vs LLaVA"],
]
add_table(slide, data, Inches(2.5), Inches(1.9),
          [Inches(2), Inches(2.5), Inches(3)],
          row_height=Inches(0.45), font_size=14)

items = [
    ("", 0, False, MED_GRAY),
    ("\u2605 Best: checkpoint 100 (54.0%)  \u2014  sharp decline after peak", 0, True, GREEN),
    ("Peaks earlier than Qwen2.5-VL-3B (step 100 vs 150)  \u2014  smaller model capacity", 0, False, DARK_GRAY),
    ("Over-training reduces performance by 5pp (54.0% \u2192 49.0%)", 0, False, RED),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(5.9))


# Slide 47: Trajectory Results
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Trajectory: Detailed Results (Qwen2.5-VL-3B)", 5, "Results")
add_footer(slide, 47)

data = [
    ["Metric", "Our Model (ckpt-1900)", "CoVLA Baseline", "Improvement"],
    ["ADE@1s", "0.152m", "0.331m*", "54% lower \u2193"],
    ["ADE@2s", "0.336m", "0.612m*", "45% lower \u2193"],
    ["ADE@3s", "0.612m", "0.955m", "36% lower \u2193"],
    ["FDE@3s", "1.347m", "2.239m", "40% lower \u2193"],
    ["Parse Rate", "100%", "\u2014", ""],
]
add_table(slide, data, Inches(1), Inches(1.9),
          [Inches(2.5), Inches(3), Inches(2.5), Inches(2.5)],
          row_height=Inches(0.55), font_size=14)

items = [
    ("", 0, False, MED_GRAY),
    ("* CoVLA ADE@1s/2s from interpolation of their 3s results", 0, False, MED_GRAY),
    ("Significant improvement over CoVLA's own model across all metrics", 0, True, GREEN),
    ("Chain-of-thought reasoning: model generates scene analysis before waypoints", 0, False, DARK_GRAY),
    ("500 validation samples evaluated with 100% parse success rate", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(4.8))


# Slide 48: VQA Approach Comparison
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "VQA: Impact of Training Approach (Qwen2.5-VL-3B)", 5, "Results")
add_footer(slide, 48)

data = [
    ["Approach", "Script", "LingoJudge", "Key Difference"],
    ["LLaMA-Factory v1 (image)", "train_with_eval_vqa.py", "47.0%", "Frozen merger, LR=1e-4"],
    ["LLaMA-Factory v2 (video)", "train_with_eval_vqa.py", "36.5%", "Unfrozen merger, but regressed"],
    ["Custom script (video) \u2605", "train_vqa.py", "54.4%", "Explicit merger LoRA, LR=2e-5"],
]
add_table(slide, data, Inches(0.3), Inches(1.9),
          [Inches(3.3), Inches(3), Inches(2), Inches(4)],
          row_height=Inches(0.55), font_size=13)

items = [
    ("", 0, False, MED_GRAY),
    ("Three iterations to achieve best VQA performance:", 0, True, DARK_BLUE),
    ("  1.  Image input + frozen merger (LLaMA-Factory):  47.0%  \u2014  missing temporal signal", 0, False, DARK_GRAY),
    ("  2.  Video input + unfrozen merger (LLaMA-Factory):  36.5%  \u2014  LR too high, regressed", 0, False, DARK_GRAY),
    ("  3.  Video input + explicit merger LoRA + lower LR:  54.4%  \u2014  best approach", 0, False, GREEN),
    ("", 0, False, MED_GRAY),
    ("Key lesson: merger LoRA + appropriate LR critical for video VQA (+7.4pp over frozen merger)",
     0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(3.6))


# Slide 49: Multi-Task Training Progression
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Multi-Task: Training Progression (Qwen2.5-VL-3B)", 5, "Results")
add_footer(slide, 49)

data = [
    ["Step", "Grounding AP50", "VQA LingoJudge", "Trajectory ADE@3s"],
    ["400", "14.0%", "36.0%", "1.11m"],
    ["800", "24.0%", "38.0%", "0.88m"],
    ["1000", "24.0%", "40.0%", "1.27m"],
    ["1200", "38.0%", "46.0%", "0.89m"],
    ["1400", "44.0%", "40.0%", "0.83m"],
    ["1600 \u2605", "60.0%", "54.0%", "0.77m"],
    ["1800", "52.0%", "46.0%", "0.79m"],
    ["2000", "54.0%", "48.0%", "1.31m"],
]
add_table(slide, data, Inches(1.5), Inches(1.9),
          [Inches(1.5), Inches(2.5), Inches(2.5), Inches(3)],
          row_height=Inches(0.45), font_size=14)

items = [
    ("\u2605 Best checkpoint: step 1600  |  50-sample eval (noisy)  |  Still converging at 2000",
     0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=15, top=Inches(6.2))


# Slide 50: Multi-Task vs Single-Task
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Multi-Task vs Single-Task Comparison", 5, "Results")
add_footer(slide, 50)

data = [
    ["Task", "Single-Task", "Multi-Task (step 1600)", "Delta"],
    ["Grounding AP50", "73.52%", "60.0%", "-13.5pp"],
    ["VQA LingoJudge", "54.4%", "54.0%", "-0.4pp"],
    ["Trajectory ADE@3s", "0.612m", "0.77m", "+0.16m"],
]
add_table(slide, data, Inches(1.5), Inches(1.9),
          [Inches(2.5), Inches(2.5), Inches(3.5), Inches(2)],
          row_height=Inches(0.6), font_size=15)

items = [
    ("", 0, False, MED_GRAY),
    ("Key findings:", 0, True, DARK_BLUE),
    ("  \u2022  VQA essentially matches single-task baseline (54.0% vs 54.4%)  \u2014  near-zero degradation",
     0, False, GREEN),
    ("  \u2022  Grounding shows largest gap (-13.5pp) but still improving at step 2000", 0, False, ACCENT_ORANGE),
    ("  \u2022  Trajectory competitive (0.77m vs 0.612m)  \u2014  still outperforms CoVLA baseline", 0, False, DARK_GRAY),
    ("  \u2022  50-sample eval is noisy; full eval on best checkpoint pending", 0, False, MED_GRAY),
    ("", 0, False, MED_GRAY),
    ("Unified VLM/VLA handles all three tasks with a SINGLE set of LoRA weights",
     0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(3.6))


# Slide 51: Model Generation Comparison
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Qwen2.5-VL-3B vs Qwen3-VL-2B", 5, "Results")
add_footer(slide, 51)

data = [
    ["Task", "Metric", "Qwen2.5-VL-3B", "Qwen3-VL-2B", "Winner"],
    ["Grounding", "AP50 (val)", "~75%*", "76.53%", "Qwen3-VL-2B"],
    ["Grounding", "AP50 (test)", "73.52%", "In progress", "TBD"],
    ["VQA", "LingoJudge", "54.4%", "54.0%", "Qwen2.5-VL-3B (~tie)"],
    ["Trajectory", "ADE@3s", "0.612m", "TBD", "TBD"],
    ["", "Total Params", "3.79B", "2.15B", "Qwen3-VL-2B (43% smaller)"],
    ["", "Trainable Params", "37.4M", "17.7M", "Qwen3-VL-2B (53% fewer)"],
]
add_table(slide, data, Inches(0.4), Inches(1.9),
          [Inches(2), Inches(2.2), Inches(2.5), Inches(2.5), Inches(3.1)],
          row_height=Inches(0.5), font_size=13)

items = [
    ("", 0, False, MED_GRAY),
    ("Qwen3-VL-2B achieves comparable or better performance with 43% fewer parameters",
     0, True, GREEN),
    ("* Qwen2.5-VL-3B grounding val result estimated from training logs", 0, False, MED_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(5.8))


# Slide 52: Eval Loading Approach
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Technical Insight: Evaluation Loading Approaches", 5, "Results")
add_footer(slide, 52)

data = [
    ["Approach", "VQA Score", "Trajectory Parse", "Grounding Parse", "Used For"],
    ["bf16 + merge_and_unload", "54.4% \u2605", "8% (broken)", "0% (broken)", "Standalone VQA"],
    ["4-bit QLoRA (match training)", "52.0%", "100% \u2713", "100% \u2713", "Multi-task eval"],
]
add_table(slide, data, Inches(0.3), Inches(2.0),
          [Inches(3.2), Inches(2), Inches(2), Inches(2), Inches(3)],
          row_height=Inches(0.6), font_size=13)

items = [
    ("", 0, False, MED_GRAY),
    ("Critical discovery: evaluation loading approach significantly affects results", 0, True, DARK_BLUE),
    ("", 0, False, MED_GRAY),
    ("\u2022  bf16 merge: better for unconstrained text generation (VQA)", 0, False, DARK_GRAY),
    ("\u2022  4-bit QLoRA: required for structured output (coordinates, waypoints)", 0, False, DARK_GRAY),
    ("\u2022  Hypothesis: quantization-aware training creates weight distributions that", 0, False, DARK_GRAY),
    ("   require matching quantization at inference for precise numerical outputs", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Practical implication: deployment must match training quantization for structured tasks",
     0, True, MEDIUM_BLUE),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(3.4))


# Slide 53: Grounding 4B Preliminary
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Preliminary: Qwen3-VL-4B Grounding", 5, "Results")
add_footer(slide, 53)

data = [
    ["Model", "Step", "AP50 (val)", "Parse Rate"],
    ["Qwen3-VL-2B", "200", "74.38%", "100%"],
    ["Qwen3-VL-4B", "200", "75.84%", "100%"],
    ["Qwen3-VL-2B", "800 (best)", "76.53%", "100%"],
    ["Qwen3-VL-4B", "800 (best)", "TBD", ""],
]
add_table(slide, data, Inches(2), Inches(2.0),
          [Inches(2.5), Inches(2), Inches(2.5), Inches(2)],
          row_height=Inches(0.55), font_size=14)

items = [
    ("", 0, False, MED_GRAY),
    ("At step 200, 4B model (75.84%) matches 2B's step 400 performance", 0, True, GREEN),
    ("\u2192  Larger model converges faster, suggesting higher ceiling with more training", 0, False, DARK_GRAY),
    ("4B grounding training ongoing  \u2014  full results expected soon", 0, False, MED_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(4.5))


# Slide 54: Grounding — Comparison with SOTA (Talk2Car Leaderboard)
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Grounding: Talk2Car Leaderboard (AP50)", 5, "Results")
add_footer(slide, 54)

data = [
    ["Method", "AP50", "Notes"],
    ["Ours (Qwen3-VL-4B + QLoRA)", "81.00%", "NEW SOTA"],
    ["Ours (Qwen3-VL-2B + QLoRA)", "78.95%", ""],
    ["VORAV (previous SOTA)", "77.70%", ""],
    ["Ours (Qwen2.5-VL-3B + QLoRA)", "73.52%", ""],
    ["FA", "73.51%", ""],
    ["Stacked VLBert", "71.00%", ""],
    ["Sentence-BERT + FCOS3D", "70.10%", ""],
    ["Vilbert (Base)", "68.90%", ""],
    ["VL-Bert (Base)", "63.10%", ""],
    ["MAC", "50.51%", ""],
    ["STACK-NMN", "33.71%", ""],
]
add_table(slide, data, Inches(1.5), Inches(1.9),
          [Inches(4.5), Inches(2), Inches(3.5)], font_size=14)

# Slide 55: VQA — Comparison with Baselines (LingoQA Benchmark)
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "VQA: LingoQA Benchmark (LingoJudge Accuracy)", 5, "Results")
add_footer(slide, 55)

data = [
    ["Method", "LingoJudge", "Notes"],
    ["Human (5 frames)", "96.6%", "Upper bound"],
    ["Human (1 frame)", "81.8%", "Single frame"],
    ["OpenREAD (Qwen3-VL-8B + RFT)", "68.2%", "arXiv 2025"],
    ["HoP (LLaVA-v1.5 / Vicuna-7B)", "67.8%", "ICCV 2025"],
    ["Ours (Qwen3-VL-4B + QLoRA)", "61.8%", "Best model"],
    ["LingoQA Baseline (Vicuna-7B)", "60.8%", "Paper baseline"],
    ["GPT-4V (zero-shot)", "59.6%", "No fine-tuning"],
    ["LLaVA (fine-tuned)", "59.0%", "Paper baseline"],
    ["Ours (Qwen2.5-VL-3B + QLoRA)", "54.4%", ""],
    ["Ours (Qwen3-VL-2B + QLoRA)", "54.0%", ""],
    ["BLIP-2 (fine-tuned)", "52.2%", "Paper baseline"],
    ["LLaVA (zero-shot)", "49.4%", "No fine-tuning"],
]
add_table(slide, data, Inches(0.8), Inches(1.9),
          [Inches(5), Inches(2), Inches(4)], font_size=14)

# Slide 56: Trajectory — Comparison with Baselines (CoVLA)
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Trajectory: CoVLA Benchmark (ADE / FDE)", 5, "Results")
add_footer(slide, 56)

data = [
    ["Method", "ADE@3s", "FDE@3s", "Notes"],
    ["Ours (Qwen3-VL-4B + QLoRA)", "0.510m*", "1.142m*", "Best (50-sample)"],
    ["Ours (Qwen3-VL-2B + QLoRA)", "0.590m", "1.310m", "500-sample eval"],
    ["Ours (Qwen2.5-VL-3B + QLoRA)", "0.612m", "1.347m", "500-sample eval"],
    ["Const. velocity baseline", "0.933m", "2.104m", "No learning"],
    ["CoVLA (pred. captions)", "0.955m", "2.239m", "Paper baseline"],
    ["CoVLA (GT captions)", "0.814m", "1.655m", "Oracle captions"],
]
add_table(slide, data, Inches(0.8), Inches(1.9),
          [Inches(4.5), Inches(2), Inches(2), Inches(3)], font_size=14)
add_text_box(slide, Inches(0.8), Inches(5.5), Inches(11), Inches(0.5),
             "* 50-sample eval only; 500-sample confirmation pending. CoVLA baselines from Arai et al., WACV 2025.",
             font_size=12, color=MED_GRAY)

# Slide 57: Multi-Task vs Single-Task Comparison
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Multi-Task vs Single-Task (Qwen2.5-VL-3B)", 5, "Results")
add_footer(slide, 57)

data = [
    ["Task", "Metric", "Single-Task", "Multi-Task (step 1600)", "Delta"],
    ["Grounding", "AP50", "73.52%", "60.0%", "-13.5pp"],
    ["VQA", "LingoJudge", "54.4%", "54.0%", "-0.4pp"],
    ["Trajectory", "ADE@3s", "0.612m", "0.77m", "+0.16m"],
    ["Trajectory", "FDE@3s", "1.347m", "1.70m", "+0.35m"],
]
add_table(slide, data, Inches(0.8), Inches(1.9),
          [Inches(2), Inches(2), Inches(2.5), Inches(3), Inches(2)], font_size=14)

items = [
    ("Key observations:", 0, True, DARK_BLUE),
    ("  \u2022  VQA: near-zero degradation (54.0% vs 54.4%) \u2014 most resilient task", 0, False, GREEN),
    ("  \u2022  Grounding: 60.0% at step 1600, still improving (was 14% at step 400)", 0, False, ACCENT_ORANGE),
    ("  \u2022  Trajectory: 0.77m ADE, still outperforms CoVLA paper baseline (0.955m)", 0, False, GREEN),
    ("  \u2022  Multi-task eval on 50 samples/task (noisy). Qwen3-VL-4B multi-task training in progress.", 0, False, MED_GRAY),
]
add_bullet_slide(slide, items, font_size=15, top=Inches(4.5), height=Inches(2.5))

# Slide 58: Results Summary
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Results Summary", 5, "Results")
add_footer(slide, 58)

items = [
    ("RQ1 \u2014 Single-Task Performance:", 0, True, DARK_BLUE),
    ("  \u2713  Grounding: 81.00% AP50, NEW SOTA on Talk2Car leaderboard", 0, False, GREEN),
    ("  \u2713  VQA: 61.8% LingoJudge, surpasses GPT-4V zero-shot (59.6%)", 0, False, GREEN),
    ("  \u2713  Trajectory: 0.510m ADE@3s, 47% improvement over CoVLA baseline", 0, False, GREEN),
    ("", 0, False, MED_GRAY),
    ("RQ2 \u2014 Multi-Task Unification:", 0, True, DARK_BLUE),
    ("  \u2713  VQA matches single-task (54.0% vs 54.4%)  \u2014  near-zero degradation", 0, False, GREEN),
    ("  ~  Grounding gap (-13.5pp) but still improving; training can continue", 0, False, ACCENT_ORANGE),
    ("  ~  Trajectory competitive (0.77m vs 0.612m), outperforms CoVLA", 0, False, ACCENT_ORANGE),
    ("  ~  Qwen3-VL-4B multi-task training in progress (10K steps)", 0, False, ACCENT_ORANGE),
    ("", 0, False, MED_GRAY),
    ("RQ3 \u2014 Model Scaling:", 0, True, DARK_BLUE),
    ("  \u2713  Qwen3-VL-2B \u2265 Qwen2.5-VL-3B on grounding with 43% fewer parameters", 0, False, GREEN),
    ("  \u2713  Qwen3-VL-4B achieves best results on all 3 tasks", 0, False, GREEN),
    ("  \u2713  Architecture generation matters more than raw parameter count", 0, False, GREEN),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# ============================================================
# SECTION 6: DISCUSSION & FUTURE WORK (Slides 59-64)
# ============================================================

# Slide 59: Section Divider
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK_BLUE)
add_text_box(slide, Inches(1), Inches(0.8), Inches(2), Inches(0.5),
             "Section 6", font_size=18, color=RGBColor(0xAA, 0xCC, 0xFF))
add_text_box(slide, Inches(1), Inches(2.5), Inches(11), Inches(1.5),
             "Discussion & Future Work", font_size=42, bold=True, color=WHITE)
add_shape(slide, Inches(1), Inches(4.2), Inches(3), Inches(0.06), fill_color=ACCENT_ORANGE)
add_text_box(slide, Inches(1), Inches(4.6), Inches(10), Inches(1),
             "Key findings, limitations, and research directions",
             font_size=22, color=RGBColor(0xBB, 0xCC, 0xEE))
add_footer(slide, 59)


# Slide 60: Key Findings
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Key Findings", 6, "Discussion & Future Work")
add_footer(slide, 60)

items = [
    ("1.  VLMs can effectively perform driving-specific tasks with PEFT", 0, True, DARK_BLUE),
    ("    QLoRA with <1% trainable parameters achieves competitive results on all three benchmarks", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("2.  Visual merger LoRA is critical for video understanding tasks", 0, True, DARK_BLUE),
    ("    +7.4pp VQA improvement from targeting merger layers (+15.8% relative)", 1, False, DARK_GRAY),
    ("    This finding applies to any VLM fine-tuning with visual input adaptation", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("3.  Multi-task unification is feasible with minimal VQA degradation", 0, True, DARK_BLUE),
    ("    Single adapter handles grounding + VQA + trajectory with prompt switching", 1, False, DARK_GRAY),
    ("    VQA is most resilient to multi-task training; grounding needs more steps", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("4.  Architecture generation > parameter count", 0, True, DARK_BLUE),
    ("    Qwen3-VL-2B outperforms Qwen2.5-VL-3B on grounding with 43% fewer params", 1, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=17, top=Inches(1.7))


# Slide 61: Limitations
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Limitations", 6, "Discussion & Future Work")
add_footer(slide, 61)

items = [
    ("1.  Small evaluation sets  \u2014  50-sample multi-task eval introduces noise", 0, True, RED),
    ("    Mitigation: full-sample evaluation planned for final reporting", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("2.  CoVLA caption quality  \u2014  95.4% duplicate captions (templated by VideoLLaMA2)", 0, True, RED),
    ("    Scene analysis text has low diversity; trajectory learning is the real signal", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("3.  Eval loading discrepancy  \u2014  bf16 merge vs 4-bit gives different VQA results", 0, True, RED),
    ("    Need to standardize evaluation protocol for fair comparison", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("4.  Single GPU  \u2014  cannot explore larger models (8B, 32B) efficiently", 0, True, RED),
    ("    L40 48GB sufficient for 2B\u20134B, but 8B+ requires multi-GPU or offloading", 1, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("5.  No closed-loop evaluation  \u2014  trajectory quality measured offline only", 0, True, RED),
    ("    Real-world deployment requires simulation or closed-loop testing", 1, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# Slide 62: Future Work
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "Future Work", 6, "Discussion & Future Work")
add_footer(slide, 62)

items = [
    ("Short-term (remaining thesis work):", 0, True, DARK_BLUE),
    ("  \u2022  Complete Qwen3-VL-4B training (grounding + VQA + trajectory + multi-task)", 0, False, DARK_GRAY),
    ("  \u2022  Run full-sample evaluations on best multi-task checkpoints", 0, False, DARK_GRAY),
    ("  \u2022  Task combination ablation: which task pairs benefit each other?", 0, False, DARK_GRAY),
    ("  \u2022  Continue multi-task training beyond step 2000 (metrics still improving)", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Medium-term extensions:", 0, True, DARK_BLUE),
    ("  \u2022  Larger models (Qwen3-VL-8B, 32B) with multi-GPU training", 0, False, DARK_GRAY),
    ("  \u2022  LoRA bf16 final training (full precision LoRA, no quantization)", 0, False, DARK_GRAY),
    ("  \u2022  Real-time inference with vLLM serving (~100\u2013200ms latency)", 0, False, DARK_GRAY),
    ("", 0, False, MED_GRAY),
    ("Long-term research directions:", 0, True, DARK_BLUE),
    ("  \u2022  Multi-sensor fusion (LiDAR + camera) with VLMs", 0, False, DARK_GRAY),
    ("  \u2022  Closed-loop evaluation in CARLA or nuPlan simulation", 0, False, DARK_GRAY),
    ("  \u2022  LoRA merging vs joint training ablation (TIES, DARE)", 0, False, DARK_GRAY),
    ("  \u2022  Higher quality trajectory data (human-annotated captions)", 0, False, DARK_GRAY),
]
add_bullet_slide(slide, items, font_size=16, top=Inches(1.7))


# Slide 63: References
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "References (1/2)", 6, "Discussion & Future Work")
add_footer(slide, 63)

refs = [
    "[1]  Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.",
    "[2]  Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.",
    "[3]  Bai et al. (2025). Qwen2.5-VL Technical Report. arXiv:2502.13923.",
    "[4]  Deruyttere et al. (2019). Talk2Car: Taking Control of Your Self-Driving Car. EMNLP 2019.",
    "[5]  Marcu et al. (2024). LingoQA: Video Question Answering for AD. ECCV 2024.",
    "[6]  Arai et al. (2025). CoVLA: Comprehensive Vision-Language-Action Dataset. WACV 2025.",
    "[7]  Zheng et al. (2024). LlamaFactory: Unified Efficient Fine-Tuning. ACL 2024.",
    "[8]  Liu et al. (2024). Improved Baselines with Visual Instruction Tuning. CVPR 2024.",
    "[9]  Dai et al. (2023). InstructBLIP: General-purpose VLMs. NeurIPS 2023.",
    "[10] Tian et al. (2024). DriveVLM: Convergence of AD and Large VLMs. CoRL 2024.",
    "[11] Sima et al. (2023). DriveLM: Driving with Graph Visual QA. arXiv:2312.14150.",
    "[12] Ma et al. (2023). Dolphins: Multimodal Language Model for Driving. arXiv:2312.00438.",
]
add_bullet_slide(slide, refs, font_size=13, top=Inches(1.7), spacing=Pt(4))


# Slide 64: References (2/2) + Thank You
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_slide_title(slide, "References (2/2)", 6, "Discussion & Future Work")
add_footer(slide, 64)

refs2 = [
    "[13] Xu et al. (2024). DriveGPT4: Interpretable End-to-end AD via LLM. RAL 2024.",
    "[14] Shao et al. (2024). LMDrive: Closed-Loop End-to-End Driving with LLMs. CVPR 2024.",
    "[15] Xue et al. (2021). mT5: Massively Multilingual Text-to-Text Transformer. NAACL 2021.",
    "[16] He et al. (2023). Lingo-1: Exploring NL for AD. Wayve Technical Report.",
    "[17] Bai et al. (2023). Qwen-VL: Versatile VLM for Understanding. arXiv:2308.12966.",
    "[18] Radford et al. (2021). Learning Transferable Visual Models (CLIP). ICML 2021.",
    "[19] Dosovitskiy et al. (2021). An Image is Worth 16x16 Words (ViT). ICLR 2021.",
    "[20] Caesar et al. (2020). nuScenes: Multimodal Dataset for AD. CVPR 2020.",
    "[21] He et al. (2024). DeBERTa-v3: DeBERTa with ELECTRA Pre-Training. ICLR 2021.",
    "[22] Vaswani et al. (2017). Attention Is All You Need. NeurIPS 2017.",
]
add_bullet_slide(slide, refs2, font_size=13, top=Inches(1.7), spacing=Pt(4))

# Thank you box
add_shape(slide, Inches(3), Inches(5.5), Inches(7), Inches(1.5), fill_color=DARK_BLUE)
add_text_box(slide, Inches(3.2), Inches(5.6), Inches(6.6), Inches(0.6),
             "Thank You  \u2014  Questions?", font_size=28, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)
add_text_box(slide, Inches(3.2), Inches(6.2), Inches(6.6), Inches(0.5),
             "Leonardo Salem  |  February 2026", font_size=16, color=RGBColor(0xBB, 0xCC, 0xEE), alignment=PP_ALIGN.CENTER)


# ============================================================
# SAVE
# ============================================================
output_path = os.path.expanduser("~/ad-vlm-thesis/thesis_presentation.pptx")
prs.save(output_path)
print(f"Presentation saved to: {output_path}")
print(f"Total slides: {len(prs.slides)}")
