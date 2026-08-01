"""
Talk2Car-Trajectory Dataset for MLP-based VLA

CRITICAL: Does NOT include trajectory text in input tokens.
Only tokenizes the prompt (system + user messages).
Trajectory is returned as array for MSE loss.

This avoids the data leakage bug where the model could "see" the trajectory
in the input sequence during training via self-attention.
"""

import os
import json
from typing import Dict, List, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from scipy.interpolate import splprep, splev


class Talk2CarTrajectoryMLPDataset(Dataset):
    """
    Dataset for MLP-based trajectory prediction.

    Input tokens: [system] + [user/images/command] + [generation_prompt]
    Output: trajectory_array (20, 2) for MSE loss

    NO trajectory text in input - this is the key difference from text-based dataset.
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        num_waypoints: int = 20,
        processor=None,
        normalize_range: float = 100.0,
        use_ego_centric: bool = True,
    ):
        self.data_root = data_root
        self.split = split
        self.num_waypoints = num_waypoints
        self.processor = processor
        self.normalize_range = normalize_range
        self.use_ego_centric = use_ego_centric
        self.pixels_per_meter = 10.0

        # Load annotations
        anno_path = os.path.join(data_root, f"talk2car_trajectory_{split}.json")
        with open(anno_path, 'r') as f:
            self.raw_data = json.load(f)

        self.samples = self._prepare_samples()
        print(f"[MLP Dataset] {split}: {len(self.samples)} samples")

    def _prepare_samples(self) -> List[Dict]:
        samples = []
        for cmd_token, item in self.raw_data.items():
            for traj_idx, trajectory in enumerate(item["trajectories"]):
                samples.append({
                    "command_token": cmd_token,
                    "command": item["command"],
                    "frontal_image": item["image"],
                    "top_down_image": item["top-down"],
                    "trajectory_raw": trajectory,
                    "egobbox": item["egobbox_top"],
                })
        return samples

    def _interpolate_trajectory(self, trajectory: List[List[float]]) -> np.ndarray:
        trajectory = np.array(trajectory)
        n = self.num_waypoints

        if len(trajectory) < 2:
            return np.tile(trajectory, (n, 1))

        if len(trajectory) == 2:
            t = np.linspace(0, 1, n)
            x = np.interp(t, [0, 1], trajectory[:, 0])
            y = np.interp(t, [0, 1], trajectory[:, 1])
            return np.stack([x, y], axis=1)

        try:
            k = min(3, len(trajectory) - 1)
            tck, _ = splprep([trajectory[:, 0], trajectory[:, 1]], s=0, k=k)
            x_new, y_new = splev(np.linspace(0, 1, n), tck)
            return np.stack([x_new, y_new], axis=1)
        except:
            t_orig = np.linspace(0, 1, len(trajectory))
            t_new = np.linspace(0, 1, n)
            x = np.interp(t_new, t_orig, trajectory[:, 0])
            y = np.interp(t_new, t_orig, trajectory[:, 1])
            return np.stack([x, y], axis=1)

    def _process_trajectory(self, trajectory_raw, egobbox) -> np.ndarray:
        # Interpolate to fixed waypoints (pixels)
        traj_px = self._interpolate_trajectory(trajectory_raw)

        # Convert to meters
        traj_m = traj_px / self.pixels_per_meter

        # Make ego-centric
        if self.use_ego_centric:
            ego_center = np.array(egobbox).mean(axis=0) / self.pixels_per_meter
            traj_m = traj_m - ego_center

        # Normalize to [-1, 1]
        traj_norm = np.clip(traj_m / self.normalize_range, -1.0, 1.0)
        return traj_norm.astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]

        # Load images
        frontal_path = os.path.join(self.data_root, f"img_{sample['frontal_image']}")
        topdown_path = os.path.join(self.data_root, "top_down", sample["top_down_image"])
        frontal_img = Image.open(frontal_path).convert("RGB")
        topdown_img = Image.open(topdown_path).convert("RGB")

        # Process trajectory
        trajectory = self._process_trajectory(sample["trajectory_raw"], sample["egobbox"])

        # Ego center for visualization
        ego_center_px = np.array(sample["egobbox"]).mean(axis=0)

        output = {
            "frontal_image": frontal_img,
            "topdown_image": topdown_img,
            "command": sample["command"],
            "trajectory_array": torch.tensor(trajectory, dtype=torch.float32),
            "ego_center_pixels": ego_center_px,
        }

        if self.processor is not None:
            output = self._process_for_vlm(output)

        return output

    def _process_for_vlm(self, sample: Dict) -> Dict:
        """Tokenize prompt WITHOUT trajectory text."""
        system_msg = (
            "You are an autonomous driving trajectory predictor. "
            "Given images and a command, output the trajectory as coordinates."
        )

        user_content = [
            {"type": "image", "image": sample["frontal_image"]},
            {"type": "image", "image": sample["topdown_image"]},
            {"type": "text", "text": (
                f"Frontal view and bird's-eye view of a driving scene.\n"
                f"Command: \"{sample['command']}\"\n"
                f"Predict the trajectory as 20 waypoints (x,y coordinates relative to ego vehicle):"
            )}
        ]

        # ONLY system + user, NO assistant/trajectory
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=[sample["frontal_image"], sample["topdown_image"]],
            return_tensors="pt",
            padding=False,
        )

        sample["input_ids"] = inputs["input_ids"].squeeze(0)
        sample["attention_mask"] = inputs["attention_mask"].squeeze(0)
        sample["pixel_values"] = inputs["pixel_values"]
        if "image_grid_thw" in inputs:
            sample["image_grid_thw"] = inputs["image_grid_thw"]

        return sample


def collate_fn_mlp(batch: List[Dict]) -> Dict[str, Any]:
    """Collate for MLP training - no labels, just trajectory arrays."""
    from torch.nn.utils.rnn import pad_sequence

    input_ids = pad_sequence([x["input_ids"] for x in batch], batch_first=True, padding_value=0)
    attention_mask = pad_sequence([x["attention_mask"] for x in batch], batch_first=True, padding_value=0)

    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "trajectory_arrays": torch.stack([x["trajectory_array"] for x in batch]),
    }

    if "pixel_values" in batch[0]:
        result["pixel_values"] = torch.cat([x["pixel_values"] for x in batch], dim=0)
    if "image_grid_thw" in batch[0]:
        result["image_grid_thw"] = torch.cat([x["image_grid_thw"] for x in batch], dim=0)

    return result
