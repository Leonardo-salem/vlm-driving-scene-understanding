"""Method 3: LoRA fine-tuning of GroundingDINO on manually corrected annotations."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from .utils import build_prompt_string, load_yolo_labels


class AnnotationDataset(Dataset):
    """Dataset that loads images and their corrected YOLO labels."""

    def __init__(
        self,
        image_dir: str,
        label_dir: str,
        processor: AutoProcessor,
        prompts: dict[str, str],
        classes: dict[int, str],
    ):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.processor = processor
        self.prompts = prompts
        self.classes = classes
        self.prompt_string = build_prompt_string(prompts)

        # Find matching image-label pairs
        self.samples = []
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        for img_path in sorted(self.image_dir.iterdir()):
            if img_path.suffix.lower() not in extensions:
                continue
            label_path = self.label_dir / (img_path.stem + ".txt")
            if label_path.exists():
                self.samples.append((str(img_path), str(label_path)))

        print(f"Found {len(self.samples)} image-label pairs for fine-tuning")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size

        # Load YOLO labels
        boxes_xyxy, class_ids = load_yolo_labels(label_path, img_w, img_h)

        # Build target labels as text matching the prompt format
        class_names = list(self.prompts.keys())
        labels = []
        for cls_id in class_ids:
            if cls_id < len(class_names):
                labels.append(self.prompts[class_names[cls_id]])
            else:
                labels.append("object")

        return {
            "image": image,
            "boxes": boxes_xyxy,
            "labels": labels,
            "class_ids": class_ids,
        }


def collate_fn(batch):
    """Custom collate — don't stack images since they may differ in size."""
    return batch


def finetune_grounding_dino(
    config: dict,
    train_image_dir: str,
    train_label_dir: str,
    output_dir: str,
):
    """Fine-tune GroundingDINO with LoRA on corrected annotation data."""
    from peft import LoraConfig, get_peft_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = config["model"]["grounding_dino"]
    ft_config = config["finetune"]

    print(f"Loading GroundingDINO from {model_id} for fine-tuning...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)

    # Apply LoRA to the model's decoder attention layers
    lora_config = LoraConfig(
        r=ft_config["lora_rank"],
        lora_alpha=ft_config["lora_alpha"],
        target_modules=[
            "self_attn.q_proj",
            "self_attn.v_proj",
            "encoder_attn.q_proj",
            "encoder_attn.v_proj",
        ],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model = model.to(device)
    model.train()

    # Dataset and loader
    prompts = config["prompts"]
    classes = config["classes"]
    dataset = AnnotationDataset(train_image_dir, train_label_dir, processor, prompts, classes)

    if len(dataset) == 0:
        print("ERROR: No training samples found. Check your image and label directories.")
        return

    loader = DataLoader(
        dataset,
        batch_size=1,  # process one image at a time due to variable box counts
        shuffle=True,
        collate_fn=collate_fn,
    )

    prompt_string = build_prompt_string(prompts)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=ft_config["learning_rate"],
        weight_decay=1e-4,
    )

    num_epochs = ft_config["epochs"]
    print(f"\nStarting LoRA fine-tuning: {num_epochs} epochs, {len(dataset)} samples")
    print(f"LoRA rank={ft_config['lora_rank']}, alpha={ft_config['lora_alpha']}")

    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0

        for batch in loader:
            sample = batch[0]
            image = sample["image"]
            target_boxes = sample["boxes"]
            target_labels = sample["labels"]

            if len(target_boxes) == 0:
                continue

            # Prepare inputs
            inputs = processor(
                images=image,
                text=prompt_string,
                return_tensors="pt",
            ).to(device)

            # Prepare targets for the model
            # GroundingDINO expects targets as list of dicts with 'boxes' and 'labels'
            img_w, img_h = image.size
            # Normalize boxes to [0, 1] range in cxcywh format
            boxes_tensor = torch.tensor(target_boxes, dtype=torch.float32)
            # Convert xyxy to cxcywh normalized
            cx = ((boxes_tensor[:, 0] + boxes_tensor[:, 2]) / 2) / img_w
            cy = ((boxes_tensor[:, 1] + boxes_tensor[:, 3]) / 2) / img_h
            w = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) / img_w
            h = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) / img_h
            normalized_boxes = torch.stack([cx, cy, w, h], dim=1).to(device)

            class_labels = torch.tensor(sample["class_ids"], dtype=torch.long).to(device)

            labels = [
                {
                    "boxes": normalized_boxes,
                    "class_labels": class_labels,
                }
            ]

            # Forward pass with labels to get loss
            outputs = model(**inputs, labels=labels)
            loss = outputs.loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1}/{num_epochs} — avg loss: {avg_loss:.4f}")

    # Save LoRA adapter
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    print(f"\nLoRA adapter saved to {output_dir}")
    print("Use it with: python annotate.py --images ... --output ... --lora-weights", output_dir)
