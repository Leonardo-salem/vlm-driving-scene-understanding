"""
Talk2Car-Trajectory Dataset for VLA (Vision-Language-Action) Training

Task: Given frontal image + top-down image + natural language command → Predict trajectory
"""

import os
import json
import copy
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset
from PIL import Image
from scipy.interpolate import splprep, splev


class Talk2CarTrajectoryDataset(Dataset):
    """
    Dataset for Talk2Car-Trajectory VLA task.

    Input: Frontal image + Top-down image + natural language command
    Output: Trajectory (20 waypoints in normalized top-down coordinates)
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        num_waypoints: int = 20,
        processor=None,
        unrolled: bool = True,
        top_down_size: Tuple[int, int] = (1200, 800),
        use_top_down: bool = True,
        use_frontal: bool = True,
    ):
        """
        Args:
            data_root: Path to dataset root containing images and annotations
            split: One of 'train', 'val', 'test'
            num_waypoints: Number of trajectory waypoints to predict
            processor: Qwen2.5-VL processor for image/text processing
            unrolled: If True, create separate sample for each trajectory option
            top_down_size: Original top-down coordinate space (for normalization)
            use_top_down: Whether to include top-down image
            use_frontal: Whether to include frontal image
        """
        self.data_root = data_root
        self.split = split
        self.num_waypoints = num_waypoints
        self.processor = processor
        self.unrolled = unrolled
        self.top_down_width, self.top_down_height = top_down_size
        self.use_top_down = use_top_down
        self.use_frontal = use_frontal

        # Load annotations
        anno_path = os.path.join(data_root, f"talk2car_trajectory_{split}.json")
        with open(anno_path, 'r') as f:
            self.raw_data = json.load(f)

        # Load command embeddings (for baseline comparison)
        emb_path = os.path.join(data_root, f"{split}_command_mapping.h5")
        mapping_path = os.path.join(data_root, f"{split}_command_mapping.json")

        with open(mapping_path, 'r') as f:
            self.cmd_mapping = json.load(f)
        self.embeddings = h5py.File(emb_path, 'r')['embeddings'][:]

        # Convert to list format
        self.data = self._prepare_data()

        print(f"Loaded {len(self.data)} samples for {split} split")
        print(f"  - Using frontal images: {use_frontal}")
        print(f"  - Using top-down images: {use_top_down}")

    def _prepare_data(self) -> List[Dict]:
        """Prepare data samples, optionally unrolling trajectories."""
        samples = []

        for cmd_token, item in self.raw_data.items():
            if self.unrolled:
                # Create separate sample for each trajectory
                for traj_idx in range(len(item["trajectories"])):
                    sample = {
                        "command_token": cmd_token,
                        "command": item["command"],
                        "frontal_image": item["image"],
                        "top_down_image": item["top-down"],
                        "trajectory": item["trajectories"][traj_idx],
                        "destination": item["destinations"][traj_idx],
                        "egobbox": item["egobbox_top"],
                        "is_legal": item["is_legal_path"][traj_idx] if "is_legal_path" in item else True,
                    }
                    # Add ground truth referred object if available (train/val only)
                    if "gt_referred_obj_top" in item:
                        sample["gt_referred_obj_top"] = item["gt_referred_obj_top"]
                    if "gt_referred_obj_front" in item:
                        sample["gt_referred_obj_front"] = item["gt_referred_obj_front"]
                    samples.append(sample)
            else:
                # Keep all trajectories together
                sample = {
                    "command_token": cmd_token,
                    "command": item["command"],
                    "frontal_image": item["image"],
                    "top_down_image": item["top-down"],
                    "trajectories": item["trajectories"],
                    "destinations": item["destinations"],
                    "egobbox": item["egobbox_top"],
                    "is_legal": item.get("is_legal_path", [True] * len(item["trajectories"])),
                }
                samples.append(sample)

        return samples

    def _normalize_trajectory(self, trajectory: List[List[float]]) -> np.ndarray:
        """
        Normalize trajectory to fixed number of waypoints using spline interpolation.

        Returns normalized trajectory in [0, 1] range.
        """
        trajectory = np.array(trajectory)

        if len(trajectory) < 2:
            trajectory = np.tile(trajectory, (self.num_waypoints, 1))
            return (trajectory / np.array([self.top_down_width, self.top_down_height])).astype(np.float32)

        if len(trajectory) == 2:
            t = np.linspace(0, 1, self.num_waypoints)
            x = np.interp(t, [0, 1], trajectory[:, 0])
            y = np.interp(t, [0, 1], trajectory[:, 1])
            normalized = np.stack([x, y], axis=1)
        else:
            try:
                tck, u = splprep([trajectory[:, 0], trajectory[:, 1]], s=0, k=min(3, len(trajectory)-1))
                u_new = np.linspace(0, 1, self.num_waypoints)
                x_new, y_new = splev(u_new, tck)
                normalized = np.stack([x_new, y_new], axis=1)
            except Exception:
                t_orig = np.linspace(0, 1, len(trajectory))
                t_new = np.linspace(0, 1, self.num_waypoints)
                x = np.interp(t_new, t_orig, trajectory[:, 0])
                y = np.interp(t_new, t_orig, trajectory[:, 1])
                normalized = np.stack([x, y], axis=1)

        # Normalize to [0, 1]
        normalized[:, 0] /= self.top_down_width
        normalized[:, 1] /= self.top_down_height

        return normalized.astype(np.float32)

    def _load_frontal_image(self, image_name: str) -> Image.Image:
        """Load frontal image. Annotation has 'train_0.jpg', file is 'img_train_0.jpg'."""
        image_path = os.path.join(self.data_root, f"img_{image_name}")
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Frontal image not found: {image_path}")
        return Image.open(image_path).convert("RGB")

    def _load_top_down_image(self, image_name: str) -> Image.Image:
        """Load top-down image from top_down folder."""
        image_path = os.path.join(self.data_root, "top_down", image_name)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Top-down image not found: {image_path}")
        return Image.open(image_path).convert("RGB")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.data[idx]

        # Load images
        images = []
        if self.use_frontal:
            frontal = self._load_frontal_image(sample["frontal_image"])
            images.append(frontal)
        if self.use_top_down:
            top_down = self._load_top_down_image(sample["top_down_image"])
            images.append(top_down)

        # Get command
        command = sample["command"]

        # Get trajectory
        if self.unrolled:
            trajectory = self._normalize_trajectory(sample["trajectory"])
        else:
            trajectory = self._normalize_trajectory(sample["trajectories"][0])

        # Get command embedding (for potential baseline comparison)
        cmd_token = sample["command_token"]
        cmd_embedding = self.embeddings[self.cmd_mapping[cmd_token]]

        output = {
            "images": images,
            "command": command,
            "trajectory": torch.tensor(trajectory, dtype=torch.float32),
            "command_token": cmd_token,
            "command_embedding": torch.tensor(cmd_embedding, dtype=torch.float32),
        }

        # Process with VLM processor if available
        if self.processor is not None:
            output = self._process_for_vlm(output)

        return output

    def _process_for_vlm(self, sample: Dict) -> Dict:
        """Process sample for Qwen2.5-VL input format."""
        images = sample["images"]
        command = sample["command"]

        # Build content list with images
        content = []

        if self.use_frontal and self.use_top_down:
            content.append({"type": "image", "image": images[0]})  # frontal
            content.append({"type": "image", "image": images[1]})  # top-down
            content.append({
                "type": "text",
                "text": f"The first image shows the frontal camera view from the ego vehicle. The second image shows the bird's eye view (top-down) of the same scene.\n\nCommand: \"{command}\"\n\nPredict the trajectory waypoints (x, y coordinates in the top-down view) for the ego vehicle to execute this command. Output the trajectory as a list of 20 waypoints."
            })
        elif self.use_frontal:
            content.append({"type": "image", "image": images[0]})
            content.append({
                "type": "text",
                "text": f"This image shows the frontal camera view from the ego vehicle.\n\nCommand: \"{command}\"\n\nPredict the trajectory waypoints for the ego vehicle to execute this command."
            })
        elif self.use_top_down:
            content.append({"type": "image", "image": images[0]})
            content.append({
                "type": "text",
                "text": f"This image shows the bird's eye view (top-down) of the driving scene.\n\nCommand: \"{command}\"\n\nPredict the trajectory waypoints for the ego vehicle to execute this command."
            })

        messages = [{"role": "user", "content": content}]

        # Process with Qwen processor
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
            padding=True,
        )

        # Squeeze batch dimension (but keep image_grid_thw as 2D)
        sample["input_ids"] = inputs["input_ids"].squeeze(0)
        sample["attention_mask"] = inputs["attention_mask"].squeeze(0)
        sample["pixel_values"] = inputs["pixel_values"]  # Don't squeeze - already (num_patches, hidden)
        if "image_grid_thw" in inputs:
            sample["image_grid_thw"] = inputs["image_grid_thw"]  # Keep as (num_images, 3)

        return sample


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Collate function for DataLoader."""
    trajectories = torch.stack([item["trajectory"] for item in batch])
    command_tokens = [item["command_token"] for item in batch]
    commands = [item["command"] for item in batch]
    command_embeddings = torch.stack([item["command_embedding"] for item in batch])

    result = {
        "trajectories": trajectories,
        "command_tokens": command_tokens,
        "commands": commands,
        "command_embeddings": command_embeddings,
    }

    # Handle VLM processed inputs if available
    if "input_ids" in batch[0]:
        from torch.nn.utils.rnn import pad_sequence

        input_ids = [item["input_ids"] for item in batch]
        attention_masks = [item["attention_mask"] for item in batch]

        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
        attention_masks = pad_sequence(attention_masks, batch_first=True, padding_value=0)

        result["input_ids"] = input_ids
        result["attention_mask"] = attention_masks

        if "pixel_values" in batch[0]:
            result["pixel_values"] = torch.cat([item["pixel_values"] for item in batch], dim=0)

        if "image_grid_thw" in batch[0]:
            result["image_grid_thw"] = torch.cat([item["image_grid_thw"] for item in batch], dim=0)

    # Keep raw images for visualization
    if "images" in batch[0]:
        result["images"] = [item["images"] for item in batch]

    return result


if __name__ == "__main__":
    # Test the dataset
    data_root = "/extra-volume-300gb/datasets/talk2car_trajectory/data"

    print("Testing dataset without processor...")
    dataset = Talk2CarTrajectoryDataset(
        data_root=data_root,
        split="train",
        num_waypoints=20,
        unrolled=True,
        use_frontal=True,
        use_top_down=True,
    )

    print(f"\nDataset size: {len(dataset)}")

    # Test loading a sample
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Command: {sample['command'][:80]}...")
    print(f"Trajectory shape: {sample['trajectory'].shape}")
    print(f"Trajectory range: [{sample['trajectory'].min():.3f}, {sample['trajectory'].max():.3f}]")
    print(f"Number of images: {len(sample['images'])}")
    print(f"Command embedding shape: {sample['command_embedding'].shape}")
