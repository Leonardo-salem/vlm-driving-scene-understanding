"""
Talk2Car-Trajectory Dataset for Text-based VLA

This dataset includes trajectory text in the input for text generation training.
For MLP-based training, use dataset_mlp.py instead.

Key design decisions:
1. Ego-centric coordinates: All waypoints relative to ego vehicle position
2. Normalized to [-1, 1] range (roughly 100m x 100m area)
3. 2 decimal places for coordinates (for text format)
"""

import os
import json
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from scipy.interpolate import splprep, splev


class Talk2CarTrajectoryTextDataset(Dataset):
    """
    Dataset that formats trajectories as text for autoregressive generation.
    
    Input: Frontal + Top-down images + Command
    Output: Trajectory as text string "x1,y1;x2,y2;...;x20,y20"
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        num_waypoints: int = 20,
        processor=None,
        coord_decimals: int = 2,
        normalize_range: float = 100.0,  # meters - trajectory range
        use_ego_centric: bool = True,
    ):
        """
        Args:
            data_root: Path to dataset root
            split: One of 'train', 'val', 'test'
            num_waypoints: Number of trajectory waypoints (default 20)
            processor: Qwen2.5-VL processor
            coord_decimals: Decimal places for coordinate strings
            normalize_range: Range in meters for normalization
            use_ego_centric: If True, coordinates are relative to ego vehicle
        """
        self.data_root = data_root
        self.split = split
        self.num_waypoints = num_waypoints
        self.processor = processor
        self.coord_decimals = coord_decimals
        self.normalize_range = normalize_range
        self.use_ego_centric = use_ego_centric

        # Top-down image size (for pixel to meter conversion)
        # From Talk2Car: 1200x800 pixels represents ~120m x 80m
        self.pixels_per_meter_x = 10.0  # 1200 / 120
        self.pixels_per_meter_y = 10.0  # 800 / 80

        # Load annotations
        anno_path = os.path.join(data_root, f"talk2car_trajectory_{split}.json")
        with open(anno_path, 'r') as f:
            self.raw_data = json.load(f)

        # Unroll: one sample per trajectory option
        self.samples = self._prepare_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
        print(f"  Ego-centric coordinates: {use_ego_centric}")
        print(f"  Coordinate decimals: {coord_decimals}")

    def _prepare_samples(self) -> List[Dict]:
        """Prepare samples, unrolling multiple trajectories per command."""
        samples = []
        
        for cmd_token, item in self.raw_data.items():
            for traj_idx, trajectory in enumerate(item["trajectories"]):
                sample = {
                    "command_token": cmd_token,
                    "command": item["command"],
                    "frontal_image": item["image"],
                    "top_down_image": item["top-down"],
                    "trajectory_raw": trajectory,  # Raw pixel coordinates
                    "egobbox": item["egobbox_top"],  # Ego vehicle corners in BEV
                    "destination": item["destinations"][traj_idx],
                }
                samples.append(sample)
        
        return samples

    def _get_ego_center(self, egobbox: List[List[float]]) -> np.ndarray:
        """Get ego vehicle center from bounding box corners."""
        egobbox = np.array(egobbox)
        return egobbox.mean(axis=0)  # (x, y) center

    def _pixels_to_meters(self, coords: np.ndarray) -> np.ndarray:
        """Convert pixel coordinates to meters."""
        coords_meters = coords.copy()
        coords_meters[:, 0] /= self.pixels_per_meter_x
        coords_meters[:, 1] /= self.pixels_per_meter_y
        return coords_meters

    def _interpolate_trajectory(self, trajectory: List[List[float]]) -> np.ndarray:
        """Interpolate trajectory to fixed number of waypoints using spline."""
        trajectory = np.array(trajectory)
        
        if len(trajectory) < 2:
            # Single point - repeat it
            return np.tile(trajectory, (self.num_waypoints, 1))
        
        if len(trajectory) == 2:
            # Linear interpolation
            t = np.linspace(0, 1, self.num_waypoints)
            x = np.interp(t, [0, 1], trajectory[:, 0])
            y = np.interp(t, [0, 1], trajectory[:, 1])
            return np.stack([x, y], axis=1)
        
        # Spline interpolation
        try:
            k = min(3, len(trajectory) - 1)
            tck, u = splprep([trajectory[:, 0], trajectory[:, 1]], s=0, k=k)
            u_new = np.linspace(0, 1, self.num_waypoints)
            x_new, y_new = splev(u_new, tck)
            return np.stack([x_new, y_new], axis=1)
        except Exception:
            # Fallback to linear
            t_orig = np.linspace(0, 1, len(trajectory))
            t_new = np.linspace(0, 1, self.num_waypoints)
            x = np.interp(t_new, t_orig, trajectory[:, 0])
            y = np.interp(t_new, t_orig, trajectory[:, 1])
            return np.stack([x, y], axis=1)

    def _process_trajectory(
        self, 
        trajectory_raw: List[List[float]], 
        egobbox: List[List[float]]
    ) -> Tuple[np.ndarray, str]:
        """
        Process trajectory: interpolate, convert to ego-centric meters, format as text.
        
        Returns:
            trajectory_array: (num_waypoints, 2) numpy array in meters
            trajectory_text: String like "0.52,0.85;0.53,0.82;..."
        """
        # Step 1: Interpolate to fixed number of waypoints (in pixels)
        trajectory_pixels = self._interpolate_trajectory(trajectory_raw)
        
        # Step 2: Convert to meters
        trajectory_meters = self._pixels_to_meters(trajectory_pixels)
        
        # Step 3: Make ego-centric (relative to ego vehicle)
        if self.use_ego_centric:
            ego_center_pixels = self._get_ego_center(egobbox)
            ego_center_meters = self._pixels_to_meters(ego_center_pixels.reshape(1, 2))[0]
            trajectory_meters = trajectory_meters - ego_center_meters
        
        # Step 4: Normalize to [-1, 1] range
        trajectory_normalized = trajectory_meters / self.normalize_range
        
        # Clip to valid range (some trajectories might exceed)
        trajectory_normalized = np.clip(trajectory_normalized, -1.0, 1.0)
        
        # Step 5: Format as text string
        trajectory_text = self._format_trajectory_text(trajectory_normalized)
        
        return trajectory_normalized.astype(np.float32), trajectory_text

    def _format_trajectory_text(self, trajectory: np.ndarray) -> str:
        """Format trajectory array as text string."""
        fmt = f".{self.coord_decimals}f"
        waypoints = []
        for x, y in trajectory:
            waypoints.append(f"{x:{fmt}},{y:{fmt}}")
        return ";".join(waypoints)

    def _load_frontal_image(self, image_name: str) -> Image.Image:
        """Load frontal image."""
        # Annotation has 'train_0.jpg', file is 'img_train_0.jpg'
        image_path = os.path.join(self.data_root, f"img_{image_name}")
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Frontal image not found: {image_path}")
        return Image.open(image_path).convert("RGB")

    def _load_top_down_image(self, image_name: str) -> Image.Image:
        """Load top-down image."""
        image_path = os.path.join(self.data_root, "top_down", image_name)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Top-down image not found: {image_path}")
        return Image.open(image_path).convert("RGB")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        
        # Load images
        frontal_img = self._load_frontal_image(sample["frontal_image"])
        topdown_img = self._load_top_down_image(sample["top_down_image"])
        
        # Process trajectory
        trajectory_array, trajectory_text = self._process_trajectory(
            sample["trajectory_raw"],
            sample["egobbox"]
        )
        
        # Get ego center in pixels
        egobbox = np.array(sample["egobbox"])
        ego_center_pixels = egobbox.mean(axis=0)

        # Build output
        output = {
            "frontal_image": frontal_img,
            "topdown_image": topdown_img,
            "command": sample["command"],
            "trajectory_array": torch.tensor(trajectory_array, dtype=torch.float32),
            "trajectory_text": trajectory_text,
            "command_token": sample["command_token"],
            "ego_center_pixels": ego_center_pixels,  # For visualization
        }
        
        # Process for VLM if processor available
        if self.processor is not None:
            output = self._process_for_vlm(output)
        
        return output

    def _process_for_vlm(self, sample: Dict) -> Dict:
        """
        Process sample for Qwen2.5-VL training.
        
        Creates input prompt and target output for causal LM training.
        """
        frontal_img = sample["frontal_image"]
        topdown_img = sample["topdown_image"]
        command = sample["command"]
        trajectory_text = sample["trajectory_text"]
        
        # System message (optional, can remove for simplicity)
        system_msg = (
            "You are an autonomous driving trajectory predictor. "
            "Given images and a command, output the trajectory as coordinates."
        )
        
        # User message with images and command
        user_content = [
            {"type": "image", "image": frontal_img},
            {"type": "image", "image": topdown_img},
            {"type": "text", "text": (
                f"Frontal view and bird's-eye view of a driving scene.\n"
                f"Command: \"{command}\"\n"
                f"Predict the trajectory as 20 waypoints (x,y coordinates relative to ego vehicle):"
            )}
        ]
        
        # Target: the trajectory as text
        assistant_content = trajectory_text
        
        # Build messages for training
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
        
        # Process with Qwen processor
        # For training, we need both input and labels
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False  # Include assistant response
        )
        
        # Also create inference prompt (without assistant response)
        messages_inference = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]
        text_inference = self.processor.apply_chat_template(
            messages_inference,
            tokenize=False,
            add_generation_prompt=True  # Add generation prompt
        )
        
        # Tokenize full sequence (for training)
        inputs_full = self.processor(
            text=[text],
            images=[frontal_img, topdown_img],
            return_tensors="pt",
            padding=False,
        )
        
        # Tokenize inference prompt (to know where labels start)
        inputs_inference = self.processor(
            text=[text_inference],
            images=[frontal_img, topdown_img],
            return_tensors="pt",
            padding=False,
        )
        
        # The labels should only be on the assistant's response (trajectory)
        # We mask out the prompt tokens
        input_ids = inputs_full["input_ids"].squeeze(0)
        prompt_length = inputs_inference["input_ids"].shape[1]
        
        labels = input_ids.clone()
        labels[:prompt_length] = -100  # Mask prompt tokens
        
        sample["input_ids"] = input_ids
        sample["attention_mask"] = inputs_full["attention_mask"].squeeze(0)
        sample["labels"] = labels
        sample["pixel_values"] = inputs_full["pixel_values"]
        
        if "image_grid_thw" in inputs_full:
            sample["image_grid_thw"] = inputs_full["image_grid_thw"]
        
        # Store prompt length for reference
        sample["prompt_length"] = prompt_length
        
        return sample


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Collate function for DataLoader with padding."""
    from torch.nn.utils.rnn import pad_sequence
    
    # Pad sequences
    input_ids = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]
    
    # Pad with appropriate values
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
    attention_masks = pad_sequence(attention_masks, batch_first=True, padding_value=0)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    
    result = {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels,
        "trajectory_arrays": torch.stack([item["trajectory_array"] for item in batch]),
        "trajectory_texts": [item["trajectory_text"] for item in batch],
        "commands": [item["command"] for item in batch],
    }
    
    # Handle pixel values (concatenate along batch dimension)
    if "pixel_values" in batch[0]:
        result["pixel_values"] = torch.cat([item["pixel_values"] for item in batch], dim=0)
    
    if "image_grid_thw" in batch[0]:
        result["image_grid_thw"] = torch.cat([item["image_grid_thw"] for item in batch], dim=0)
    
    return result


def parse_trajectory_text(
    text: str, 
    num_waypoints: int = 20,
    normalize_range: float = 100.0
) -> Optional[np.ndarray]:
    """
    Parse trajectory text back to numpy array.
    
    Args:
        text: String like "0.52,0.85;0.53,0.82;..."
        num_waypoints: Expected number of waypoints
        normalize_range: Range used for normalization (to convert back to meters)
    
    Returns:
        trajectory: (num_waypoints, 2) array in meters, or None if parsing fails
    """
    try:
        # Clean up text (remove any extra whitespace, quotes, etc.)
        text = text.strip().strip('"').strip("'")
        
        # Split by semicolon
        waypoints_str = text.split(";")
        
        waypoints = []
        for wp_str in waypoints_str:
            wp_str = wp_str.strip()
            if not wp_str:
                continue
            
            parts = wp_str.split(",")
            if len(parts) != 2:
                continue
            
            x, y = float(parts[0]), float(parts[1])
            waypoints.append([x, y])
        
        if len(waypoints) == 0:
            return None
        
        trajectory = np.array(waypoints)
        
        # If we got fewer waypoints, interpolate to expected number
        if len(waypoints) < num_waypoints:
            t_orig = np.linspace(0, 1, len(waypoints))
            t_new = np.linspace(0, 1, num_waypoints)
            x = np.interp(t_new, t_orig, trajectory[:, 0])
            y = np.interp(t_new, t_orig, trajectory[:, 1])
            trajectory = np.stack([x, y], axis=1)
        elif len(waypoints) > num_waypoints:
            # Subsample
            indices = np.linspace(0, len(waypoints) - 1, num_waypoints).astype(int)
            trajectory = trajectory[indices]
        
        # Convert from normalized [-1, 1] to meters
        trajectory_meters = trajectory * normalize_range
        
        return trajectory_meters.astype(np.float32)
    
    except Exception as e:
        print(f"Failed to parse trajectory: {e}")
        return None


if __name__ == "__main__":
    # Test the dataset
    print("Testing Talk2CarTrajectoryTextDataset...")

    data_root = "/extra-volume-300gb/datasets/talk2car_trajectory/data"

    dataset = Talk2CarTrajectoryTextDataset(
        data_root=data_root,
        split="train",
        num_waypoints=20,
        processor=None,
        use_ego_centric=True,
    )

    print(f"\nDataset size: {len(dataset)}")

    sample = dataset[0]
    print(f"\nSample keys: {list(sample.keys())}")
    print(f"Command: {sample['command'][:80]}...")
    print(f"Trajectory text: {sample['trajectory_text'][:100]}...")
    print(f"Trajectory array shape: {sample['trajectory_array'].shape}")
    print(f"Trajectory range: [{sample['trajectory_array'].min():.3f}, {sample['trajectory_array'].max():.3f}]")

    # Test parsing
    parsed = parse_trajectory_text(sample['trajectory_text'])
    print(f"\nParsed trajectory shape: {parsed.shape}")
    print(f"Parse-back error: {np.abs(parsed/100 - sample['trajectory_array'].numpy()).mean():.6f}")

    print("\n✓ Dataset test passed!")
