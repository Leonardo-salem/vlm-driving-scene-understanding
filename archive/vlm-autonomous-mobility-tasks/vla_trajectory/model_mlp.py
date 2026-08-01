"""
MLP Trajectory Head for VLA

Instead of generating trajectory as text, we:
1. Extract hidden state from VLM (after processing images + command)
2. Pass through MLP to directly predict (20, 2) coordinates
3. Use MSE loss on coordinates + direction classification loss

CRITICAL: This model must be used with Talk2CarTrajectoryMLPDataset which
does NOT include trajectory text in the input. The hidden state is extracted
at the LAST token position - if trajectory text is included in input, the
model will "see" the answer via self-attention, causing data leakage.

With proper dataset (no trajectory text):
- Input: [system] + [user/images/command] + [assistant prompt]
- Last token hidden state encodes visual + command info only
- MLP predicts trajectory from this encoding

V2 FIXES (2026-02-04):
- Added direction classification head (left/straight/right)
- Combined loss: MSE + direction_weight * CrossEntropy
- Changed ReLU to LeakyReLU to preserve negative signal
- This addresses the MLP collapse issue found during debugging
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple
import numpy as np
from transformers import Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType


def classify_direction(trajectory: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
    """
    Classify trajectory direction based on endpoint Y coordinate.

    Args:
        trajectory: (batch, num_waypoints, 2) normalized coordinates
        threshold: Y threshold for straight classification (in normalized units)
                   Default 0.01 gives ~44% left, ~22% straight, ~34% right distribution

    Returns:
        direction_labels: (batch,) with 0=left, 1=straight, 2=right

    In ego-centric coordinates:
        - Negative Y = left turn
        - Positive Y = right turn

    Note: Classification is based on WHERE the trajectory goes, not on command keywords.
    Commands like "park near that car" don't specify direction explicitly - the trajectory
    endpoint tells us the actual direction.
    """
    # Get endpoint Y coordinate
    endpoint_y = trajectory[:, -1, 1]  # (batch,)

    # Classify: 0=left (negative Y), 1=straight (near zero), 2=right (positive Y)
    direction_labels = torch.ones_like(endpoint_y, dtype=torch.long)  # Default: straight
    direction_labels[endpoint_y < -threshold] = 0  # Left
    direction_labels[endpoint_y > threshold] = 2   # Right

    return direction_labels


class TrajectoryMLP(nn.Module):
    """
    MLP head that predicts trajectory coordinates from VLM hidden state.

    V2: Also predicts direction (left/straight/right) for auxiliary loss.

    Input: (batch, hidden_size) - hidden state from VLM
    Output:
        - trajectory: (batch, num_waypoints, 2) - trajectory coordinates
        - direction_logits: (batch, 3) - left/straight/right classification
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_waypoints: int = 20,
        mlp_hidden_dims: List[int] = [1024, 512, 256],
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_waypoints = num_waypoints
        self.output_dim = num_waypoints * 2  # x, y for each waypoint

        # Build MLP layers with LeakyReLU (preserves some negative signal)
        layers = []
        in_dim = hidden_size

        for out_dim in mlp_hidden_dims:
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LeakyReLU(0.1),  # Changed from ReLU - preserves negative signal
                nn.Dropout(dropout),
            ])
            in_dim = out_dim

        # Final output layer for trajectory
        layers.append(nn.Linear(in_dim, self.output_dim))

        self.mlp = nn.Sequential(*layers)

        # Direction classification head (shares early layers, branches at last hidden)
        # 0 = left (negative Y endpoint), 1 = straight, 2 = right (positive Y endpoint)
        self.direction_head = nn.Sequential(
            nn.Linear(mlp_hidden_dims[-1], 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(64, 3),  # 3 classes: left, straight, right
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize MLP weights."""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for module in self.direction_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, hidden_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            hidden_state: (batch, hidden_size) from VLM

        Returns:
            dict with:
                - trajectory: (batch, num_waypoints, 2) coordinates
                - direction_logits: (batch, 3) logits for left/straight/right
        """
        # Pass through MLP layers except final
        x = hidden_state
        for i, layer in enumerate(self.mlp[:-1]):  # All except last Linear
            x = layer(x)

        # Get intermediate representation (after last hidden layer, before final linear)
        # This is after the last LeakyReLU+Dropout, shape (batch, 256)
        intermediate = x

        # Trajectory output
        trajectory_flat = self.mlp[-1](x)  # Final linear: 256 -> 40
        trajectory = trajectory_flat.reshape(-1, self.num_waypoints, 2)

        # Direction classification from intermediate representation
        direction_logits = self.direction_head(intermediate)

        return {
            "trajectory": trajectory,
            "direction_logits": direction_logits,
        }


class Qwen25VL_TrajectoryMLP(nn.Module):
    """
    VLM + MLP trajectory head.

    Architecture:
        [Images + Command] → Qwen2.5-VL → hidden state → MLP → (20, 2) coordinates
                                                          ↘ Direction Head → (3,) logits

    Training:
        - VLM is frozen or has LoRA adapters
        - MLP is fully trainable
        - Loss = MSE on coordinates + direction_weight * CrossEntropy on direction

    V2: Added direction classification loss to force model to learn direction.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        num_waypoints: int = 20,
        mlp_hidden_dims: List[int] = [1024, 512, 256],
        mlp_dropout: float = 0.1,
        use_qlora: bool = True,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        freeze_vlm: bool = False,  # If True, only train MLP
        direction_weight: float = 0.5,  # Weight for direction classification loss
    ):
        super().__init__()

        self.model_name = model_name
        self.num_waypoints = num_waypoints
        self.use_qlora = use_qlora
        self.freeze_vlm = freeze_vlm
        self.direction_weight = direction_weight

        # Load VLM
        print(f"Loading {model_name}...")

        if use_qlora:
            print("Using QLoRA (4-bit quantization)...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
        else:
            self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )

        # Get hidden size from config
        self.hidden_size = self.vlm.config.hidden_size
        print(f"VLM hidden size: {self.hidden_size}")

        # Apply LoRA if not freezing VLM entirely
        if not freeze_vlm and use_qlora:
            print("Applying LoRA to VLM...")
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                task_type=TaskType.CAUSAL_LM,
            )
            self.vlm = get_peft_model(self.vlm, lora_config)
            self.vlm.print_trainable_parameters()

        # Freeze VLM if specified
        if freeze_vlm:
            print("Freezing VLM completely...")
            for param in self.vlm.parameters():
                param.requires_grad = False

        # Enable gradient checkpointing
        self.vlm.gradient_checkpointing_enable()
        if hasattr(self.vlm, "enable_input_require_grads"):
            self.vlm.enable_input_require_grads()

        # Create MLP trajectory head
        print(f"Creating MLP trajectory head...")
        self.trajectory_mlp = TrajectoryMLP(
            hidden_size=self.hidden_size,
            num_waypoints=num_waypoints,
            mlp_hidden_dims=mlp_hidden_dims,
            dropout=mlp_dropout,
        )

        # Move MLP to same device and dtype as VLM
        vlm_device = next(self.vlm.parameters()).device
        vlm_dtype = torch.float32  # MLP should use float32 for stability
        self.trajectory_mlp = self.trajectory_mlp.to(device=vlm_device, dtype=vlm_dtype)

        print(f"MLP parameters: {sum(p.numel() for p in self.trajectory_mlp.parameters()):,}")
        print(f"MLP device: {vlm_device}, dtype: {vlm_dtype}")

    def extract_hidden_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract hidden state from VLM at the last token position.

        Returns:
            hidden_state: (batch, hidden_size)
        """
        # Forward through VLM with output_hidden_states=True
        outputs = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
            return_dict=True,
        )

        # Get last layer hidden states: (batch, seq_len, hidden_size)
        last_hidden_state = outputs.hidden_states[-1]

        # Get hidden state at the last token position for each sample
        # We need to find the actual last token (not padding)
        batch_size = input_ids.shape[0]

        # Find last non-padding position for each sample
        seq_lengths = attention_mask.sum(dim=1) - 1  # -1 to get index

        # Extract hidden state at last position
        hidden_states = []
        for i in range(batch_size):
            last_pos = seq_lengths[i].item()
            hidden_states.append(last_hidden_state[i, int(last_pos), :])

        hidden_state = torch.stack(hidden_states, dim=0)  # (batch, hidden_size)

        return hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        trajectory_gt: Optional[torch.Tensor] = None,  # (batch, 20, 2)
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            pixel_values: (batch * num_images, channels, height, width)
            image_grid_thw: (batch * num_images, 3)
            trajectory_gt: (batch, num_waypoints, 2) ground truth coordinates

        Returns:
            Dictionary with 'loss', 'trajectory_pred', 'direction_logits', and 'hidden_state'
        """
        # Extract hidden state from VLM
        hidden_state = self.extract_hidden_state(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )

        # Convert to float32 for MLP (VLM outputs bfloat16)
        hidden_state = hidden_state.float()

        # Predict trajectory and direction through MLP
        mlp_output = self.trajectory_mlp(hidden_state)
        trajectory_pred = mlp_output["trajectory"]  # (batch, 20, 2)
        direction_logits = mlp_output["direction_logits"]  # (batch, 3)

        result = {
            "trajectory_pred": trajectory_pred,
            "direction_logits": direction_logits,
            "hidden_state": hidden_state,
        }

        # Compute loss if GT provided
        if trajectory_gt is not None:
            # Ensure GT is float32 to match predictions
            trajectory_gt = trajectory_gt.float()

            # MSE loss on trajectory coordinates
            mse_loss = F.mse_loss(trajectory_pred, trajectory_gt)

            # Direction classification loss
            direction_labels = classify_direction(trajectory_gt)  # (batch,)
            direction_loss = F.cross_entropy(direction_logits, direction_labels)

            # Combined loss
            total_loss = mse_loss + self.direction_weight * direction_loss

            result["loss"] = total_loss
            result["mse_loss"] = mse_loss
            result["direction_loss"] = direction_loss

            # Also compute direction accuracy for logging
            direction_pred = direction_logits.argmax(dim=1)
            direction_correct = (direction_pred == direction_labels).float().mean()
            result["direction_accuracy"] = direction_correct

        return result

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict trajectory and direction (inference mode).

        Returns:
            trajectory: (batch, num_waypoints, 2) in normalized coordinates
            direction: (batch,) predicted direction (0=left, 1=straight, 2=right)
        """
        with torch.no_grad():
            result = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        trajectory = result["trajectory_pred"]
        direction = result["direction_logits"].argmax(dim=1)
        return trajectory, direction

    def save_pretrained(self, path: str):
        """Save model (LoRA weights + MLP weights)."""
        import os
        os.makedirs(path, exist_ok=True)

        # Save LoRA weights if applicable
        if hasattr(self.vlm, 'save_pretrained'):
            self.vlm.save_pretrained(os.path.join(path, "vlm_lora"))

        # Save MLP weights
        torch.save(self.trajectory_mlp.state_dict(), os.path.join(path, "trajectory_mlp.pt"))

        # Save config
        config = {
            "model_name": self.model_name,
            "num_waypoints": self.num_waypoints,
            "hidden_size": self.hidden_size,
            "use_qlora": self.use_qlora,
            "freeze_vlm": self.freeze_vlm,
        }
        torch.save(config, os.path.join(path, "config.pt"))

        print(f"Model saved to {path}")

    def load_pretrained(self, path: str):
        """Load MLP weights (LoRA weights loaded separately)."""
        import os

        # Load MLP weights
        mlp_path = os.path.join(path, "trajectory_mlp.pt")
        self.trajectory_mlp.load_state_dict(torch.load(mlp_path))

        print(f"MLP weights loaded from {mlp_path}")


def compute_ade(pred: np.ndarray, gt: np.ndarray) -> float:
    """Average Displacement Error in meters."""
    if pred is None:
        return float('inf')
    distances = np.linalg.norm(pred - gt, axis=1)
    return float(distances.mean())


def compute_fde(pred: np.ndarray, gt: np.ndarray) -> float:
    """Final Displacement Error in meters."""
    if pred is None:
        return float('inf')
    return float(np.linalg.norm(pred[-1] - gt[-1]))


if __name__ == "__main__":
    print("Testing TrajectoryMLP V2...")

    # Test MLP alone
    mlp = TrajectoryMLP(hidden_size=2048, num_waypoints=20)
    dummy_hidden = torch.randn(4, 2048)
    output = mlp(dummy_hidden)
    print(f"MLP input: {dummy_hidden.shape}")
    print(f"Trajectory output: {output['trajectory'].shape}")
    print(f"Direction logits: {output['direction_logits'].shape}")
    assert output["trajectory"].shape == (4, 20, 2), f"Expected (4, 20, 2), got {output['trajectory'].shape}"
    assert output["direction_logits"].shape == (4, 3), f"Expected (4, 3), got {output['direction_logits'].shape}"

    # Test direction classification (threshold=0.01)
    dummy_trajectory = torch.randn(4, 20, 2)
    dummy_trajectory[0, -1, 1] = -0.05  # Left (< -0.01)
    dummy_trajectory[1, -1, 1] = 0.005  # Straight (within [-0.01, 0.01])
    dummy_trajectory[2, -1, 1] = 0.05   # Right (> 0.01)
    dummy_trajectory[3, -1, 1] = -0.02  # Left

    labels = classify_direction(dummy_trajectory)
    print(f"Direction labels: {labels}")  # Should be [0, 1, 2, 0]
    assert labels[0] == 0, "Expected left"
    assert labels[1] == 1, "Expected straight"
    assert labels[2] == 2, "Expected right"
    assert labels[3] == 0, "Expected left"

    print("\n✓ TrajectoryMLP V2 test passed!")
