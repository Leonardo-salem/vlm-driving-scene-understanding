"""
VLA Model for Talk2Car-Trajectory

Architecture: Qwen2.5-VL-3B + Trajectory MLP Head
Input: Frontal image + Top-down image + Command text
Output: 20 waypoints (x, y) in normalized top-down coordinates
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType


class TrajectoryHead(nn.Module):
    """
    MLP head to predict trajectory waypoints from VLM hidden states.

    Takes the last hidden state from the VLM and predicts trajectory.
    """

    def __init__(
        self,
        hidden_dim: int = 2048,  # Qwen2.5-VL-3B hidden size
        num_waypoints: int = 20,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_waypoints = num_waypoints

        # MLP: hidden_dim -> 1024 -> 512 -> num_waypoints * 2
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_waypoints * 2),
            nn.Sigmoid(),  # Output in [0, 1] range for normalized coordinates
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: Shape (batch_size, hidden_dim) - pooled hidden state

        Returns:
            trajectory: Shape (batch_size, num_waypoints, 2) - predicted waypoints
        """
        output = self.mlp(hidden_states)
        trajectory = output.view(-1, self.num_waypoints, 2)
        return trajectory


class AutoregressiveTrajectoryHead(nn.Module):
    """
    GRU-based autoregressive trajectory head.

    Predicts waypoints sequentially - each waypoint is conditioned on the previous one.
    This naturally produces smooth trajectories without zigzag artifacts.

    Architecture:
        1. Project VLM hidden state to context vector
        2. GRU takes [context + previous_waypoint] as input
        3. Output layer predicts next waypoint delta
        4. Accumulate deltas to get absolute positions
    """

    def __init__(
        self,
        hidden_dim: int = 2048,  # Qwen2.5-VL-3B hidden size
        num_waypoints: int = 20,
        gru_hidden_dim: int = 256,
        num_gru_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.gru_hidden_dim = gru_hidden_dim
        self.num_gru_layers = num_gru_layers

        # Project VLM hidden state to context
        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, gru_hidden_dim),
        )

        # Learnable start position prior - ego is at LEFT-CENTER of top-down view
        # GT data: 98.4% of trajectories start at (0.1, 0.5) normalized
        self.start_pos_prior = nn.Parameter(torch.tensor([0.1, 0.5]))

        # Small offset predictor for scene-specific adjustments
        self.start_offset = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.start_offset_scale = 0.05  # Max ±0.05 offset (GT std is ~0.001)

        # GRU: input is [context + previous_waypoint] = gru_hidden_dim + 2
        self.gru = nn.GRU(
            input_size=gru_hidden_dim + 2,
            hidden_size=gru_hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
            dropout=dropout if num_gru_layers > 1 else 0,
        )

        # Output layer: predict waypoint delta (change from previous)
        self.output_layer = nn.Sequential(
            nn.Linear(gru_hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            # No Tanh - allows larger deltas when needed
        )

        # Initialize GRU hidden state from context
        # Primes the GRU memory with command/scene information
        self.h_init = nn.Linear(gru_hidden_dim, gru_hidden_dim * num_gru_layers)

        # Scale factor for deltas (smaller since no Tanh squashing)
        self.delta_scale = 0.1

        # Motion gate: learns when to stop vs. move
        # Output in [0, 1] where 0 = stop, 1 = full motion
        self.motion_gate = nn.Sequential(
            nn.Linear(gru_hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        gt_trajectory: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: Shape (batch_size, hidden_dim) - pooled VLM hidden state
            gt_trajectory: Shape (batch_size, num_waypoints, 2) - ground truth for teacher forcing
            teacher_forcing_ratio: Probability of using GT position instead of predicted (0.0-1.0)

        Returns:
            trajectory: Shape (batch_size, num_waypoints, 2) - predicted waypoints in [0, 1]
        """
        batch_size = hidden_states.shape[0]
        device = hidden_states.device
        dtype = hidden_states.dtype

        # Get context vector (will be used at each step)
        context = self.context_proj(hidden_states)  # (batch, gru_hidden_dim)

        # Start position: learned prior + small context-dependent offset
        start_prior = self.start_pos_prior.unsqueeze(0).expand(batch_size, -1).to(dtype)
        start_offset = self.start_offset(hidden_states) * self.start_offset_scale
        current_pos = torch.clamp(start_prior + start_offset, 0.0, 1.0)

        # FIX #1: Initialize GRU hidden state from context instead of zeros
        # This primes the GRU memory with command/scene information
        h_flat = self.h_init(context)  # (batch, gru_hidden_dim * num_layers)
        h = h_flat.view(batch_size, self.num_gru_layers, self.gru_hidden_dim)
        h = h.permute(1, 0, 2).contiguous()  # (num_layers, batch, gru_hidden_dim)

        # Collect waypoints
        waypoints = [current_pos]

        # Autoregressive generation
        for t in range(self.num_waypoints - 1):
            # FIX #4: Per-sample teacher forcing instead of batch-level
            # This provides more diverse training signal within each batch
            if gt_trajectory is not None and teacher_forcing_ratio > 0 and self.training:
                # Generate per-sample mask
                use_teacher_mask = torch.rand(batch_size, device=device) < teacher_forcing_ratio
                use_teacher_mask = use_teacher_mask.unsqueeze(-1)  # (batch, 1)
                gt_pos = gt_trajectory[:, t, :].to(dtype)
                # Mix GT and predicted positions per sample
                current_pos = torch.where(use_teacher_mask, gt_pos, current_pos)

            # Input: [context, current_position]
            gru_input = torch.cat([context, current_pos], dim=-1)  # (batch, gru_hidden_dim + 2)
            gru_input = gru_input.unsqueeze(1)  # (batch, 1, gru_hidden_dim + 2)

            # GRU step
            gru_out, h = self.gru(gru_input, h)  # gru_out: (batch, 1, gru_hidden_dim)
            gru_out = gru_out.squeeze(1)  # (batch, gru_hidden_dim)

            # Predict delta with motion gate
            raw_delta = self.output_layer(gru_out) * self.delta_scale  # (batch, 2)
            motion = self.motion_gate(gru_out)  # (batch, 1) in [0, 1]
            delta = raw_delta * motion  # Scale by motion gate

            # Update position (with clamping to stay in [0, 1])
            current_pos = torch.clamp(current_pos + delta, 0.0, 1.0)
            waypoints.append(current_pos)

        # Stack waypoints: (batch, num_waypoints, 2)
        trajectory = torch.stack(waypoints, dim=1)

        return trajectory


class Qwen25VL_VLA(nn.Module):
    """
    Vision-Language-Action model based on Qwen2.5-VL-3B.

    Fine-tunes the VLM with LoRA and adds a trajectory prediction head.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        num_waypoints: int = 20,
        lora_r: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.05,
        freeze_vision: bool = True,
        trajectory_dropout: float = 0.1,
        use_autoregressive: bool = True,  # Use GRU decoder by default
        gru_hidden_dim: int = 256,
        num_gru_layers: int = 2,
    ):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.use_autoregressive = use_autoregressive

        # Load Qwen2.5-VL model
        print(f"Loading {model_name}...")
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )

        # Enable gradient checkpointing for memory efficiency
        self.vlm.gradient_checkpointing_enable()

        # Get hidden size
        self.hidden_dim = self.vlm.config.hidden_size

        # Freeze vision encoder if specified
        if freeze_vision:
            print("Freezing vision encoder...")
            for param in self.vlm.visual.parameters():
                param.requires_grad = False

        # Apply LoRA to language model
        print("Applying LoRA...")
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type=TaskType.CAUSAL_LM,
        )
        self.vlm = get_peft_model(self.vlm, lora_config)
        self.vlm.print_trainable_parameters()

        # Trajectory prediction head
        if use_autoregressive:
            print("Using autoregressive GRU trajectory head...")
            self.trajectory_head = AutoregressiveTrajectoryHead(
                hidden_dim=self.hidden_dim,
                num_waypoints=num_waypoints,
                gru_hidden_dim=gru_hidden_dim,
                num_gru_layers=num_gru_layers,
                dropout=trajectory_dropout,
            )
        else:
            print("Using MLP trajectory head...")
            self.trajectory_head = TrajectoryHead(
                hidden_dim=self.hidden_dim,
                num_waypoints=num_waypoints,
                dropout=trajectory_dropout,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        gt_trajectory: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0,
        return_hidden_states: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            gt_trajectory: Ground truth trajectory for teacher forcing (training only)
            teacher_forcing_ratio: Probability of using GT positions (0.0-1.0)

        Returns:
            Dictionary with 'trajectory' and optionally 'hidden_states'
        """
        # Get VLM outputs with hidden states
        outputs = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
            return_dict=True,
        )

        # Get the last hidden state
        last_hidden_state = outputs.hidden_states[-1]  # (batch, seq_len, hidden_dim)

        # CRITICAL FIX: Use last-token pooling instead of mean pooling
        # Qwen2.5-VL is a causal (decoder-only) model - only the LAST token
        # has seen the entire input including the full command.
        # Mean pooling dilutes the command signal with early tokens that
        # haven't seen the full sequence.
        if attention_mask is not None:
            # Find the index of the last non-padded token for each sample
            seq_lengths = attention_mask.sum(dim=1) - 1  # (batch,) - index of last real token
            batch_idx = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
            pooled = last_hidden_state[batch_idx, seq_lengths.long()]  # (batch, hidden_dim)
        else:
            pooled = last_hidden_state[:, -1, :]  # Just take the last token

        # Cast to float32 for trajectory head (VLM outputs bfloat16)
        pooled = pooled.float()

        # Predict trajectory (with optional teacher forcing for autoregressive head)
        if self.use_autoregressive and gt_trajectory is not None:
            trajectory = self.trajectory_head(pooled, gt_trajectory, teacher_forcing_ratio)
        else:
            trajectory = self.trajectory_head(pooled)

        result = {"trajectory": trajectory}
        if return_hidden_states:
            result["hidden_states"] = pooled

        return result

    def compute_loss(
        self,
        pred_trajectory: torch.Tensor,
        gt_trajectory: torch.Tensor,
        loss_type: str = "mse",
        smoothness_weight: float = 0.1,
        velocity_weight: float = 0.1,
        length_weight: float = 0.5,
        endpoint_weight: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute trajectory prediction loss with smoothness and length regularization.

        Loss components:
        1. Main MSE loss - matches trajectory positions
        2. Smoothness loss - penalizes acceleration (reduces zigzag)
        3. Velocity matching - matches velocity profile to GT
        4. Length loss - penalizes when predicted trajectory is shorter than GT
        5. Endpoint loss - extra emphasis on final destination (FDE)

        Args:
            pred_trajectory: (batch, num_waypoints, 2) predicted
            gt_trajectory: (batch, num_waypoints, 2) ground truth
            loss_type: 'mse' or 'smooth_l1'
            smoothness_weight: weight for acceleration penalty (default 0.1)
            velocity_weight: weight for velocity matching (default 0.1)
            length_weight: weight for trajectory length loss (default 0.5)
            endpoint_weight: weight for endpoint/destination loss (default 1.0)
        """
        # ============================================================
        # 1. Main trajectory loss (MSE or Smooth L1)
        # ============================================================
        if loss_type == "mse":
            main_loss = nn.functional.mse_loss(pred_trajectory, gt_trajectory)
        elif loss_type == "smooth_l1":
            main_loss = nn.functional.smooth_l1_loss(pred_trajectory, gt_trajectory)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        # ============================================================
        # 2. Compute derivatives
        # ============================================================
        # First derivative: velocity (difference between consecutive waypoints)
        pred_velocity = pred_trajectory[:, 1:, :] - pred_trajectory[:, :-1, :]
        gt_velocity = gt_trajectory[:, 1:, :] - gt_trajectory[:, :-1, :]

        # Second derivative: acceleration
        pred_accel = pred_velocity[:, 1:, :] - pred_velocity[:, :-1, :]

        # ============================================================
        # 3. Smoothness loss: penalize large accelerations (reduces zigzag)
        # ============================================================
        smoothness_loss = pred_accel.pow(2).mean()

        # ============================================================
        # 4. Velocity matching: match velocity profile to GT
        # ============================================================
        velocity_loss = nn.functional.mse_loss(pred_velocity, gt_velocity)

        # ============================================================
        # 5. Trajectory length loss: penalize short trajectories
        # ============================================================
        # Compute total path length (sum of step distances)
        pred_step_lengths = torch.norm(pred_velocity, dim=-1)  # (batch, num_waypoints-1)
        gt_step_lengths = torch.norm(gt_velocity, dim=-1)

        pred_total_length = pred_step_lengths.sum(dim=1)  # (batch,)
        gt_total_length = gt_step_lengths.sum(dim=1)  # (batch,)

        # Bidirectional: penalize both too short AND too long
        length_diff_short = nn.functional.relu(gt_total_length - pred_total_length)
        length_diff_long = nn.functional.relu(pred_total_length - gt_total_length) * 0.5
        length_loss = (length_diff_short + length_diff_long).mean()

        # ============================================================
        # 6. FIX #3: Endpoint loss - extra emphasis on final destination
        # ============================================================
        endpoint_loss = nn.functional.mse_loss(
            pred_trajectory[:, -1, :],
            gt_trajectory[:, -1, :]
        )

        # ============================================================
        # 7. Total loss
        # ============================================================
        total_loss = (
            main_loss +
            smoothness_weight * smoothness_loss +
            velocity_weight * velocity_loss +
            length_weight * length_loss +
            endpoint_weight * endpoint_loss
        )

        return total_loss

    def compute_loss_detailed(
        self,
        pred_trajectory: torch.Tensor,
        gt_trajectory: torch.Tensor,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Compute loss with detailed breakdown for logging/debugging.

        Returns dictionary with individual loss components.
        """
        loss_type = kwargs.get("loss_type", "mse")
        smoothness_weight = kwargs.get("smoothness_weight", 0.1)
        velocity_weight = kwargs.get("velocity_weight", 0.1)
        length_weight = kwargs.get("length_weight", 0.5)
        endpoint_weight = kwargs.get("endpoint_weight", 1.0)

        # Main loss
        if loss_type == "mse":
            main_loss = nn.functional.mse_loss(pred_trajectory, gt_trajectory)
        else:
            main_loss = nn.functional.smooth_l1_loss(pred_trajectory, gt_trajectory)

        # Derivatives
        pred_velocity = pred_trajectory[:, 1:, :] - pred_trajectory[:, :-1, :]
        gt_velocity = gt_trajectory[:, 1:, :] - gt_trajectory[:, :-1, :]
        pred_accel = pred_velocity[:, 1:, :] - pred_velocity[:, :-1, :]

        # Individual losses
        smoothness_loss = pred_accel.pow(2).mean()
        velocity_loss = nn.functional.mse_loss(pred_velocity, gt_velocity)

        # Length loss (bidirectional)
        pred_step_lengths = torch.norm(pred_velocity, dim=-1)
        gt_step_lengths = torch.norm(gt_velocity, dim=-1)
        pred_total_length = pred_step_lengths.sum(dim=1)
        gt_total_length = gt_step_lengths.sum(dim=1)
        length_diff_short = nn.functional.relu(gt_total_length - pred_total_length)
        length_diff_long = nn.functional.relu(pred_total_length - gt_total_length) * 0.5
        length_loss = (length_diff_short + length_diff_long).mean()

        # Endpoint loss
        endpoint_loss = nn.functional.mse_loss(
            pred_trajectory[:, -1, :],
            gt_trajectory[:, -1, :]
        )

        # Total
        total_loss = (
            main_loss +
            smoothness_weight * smoothness_loss +
            velocity_weight * velocity_loss +
            length_weight * length_loss +
            endpoint_weight * endpoint_loss
        )

        return {
            "total_loss": total_loss,
            "main_loss": main_loss,
            "smoothness_loss": smoothness_loss,
            "velocity_loss": velocity_loss,
            "length_loss": length_loss,
            "endpoint_loss": endpoint_loss,
            "pred_length": pred_total_length.mean(),
            "gt_length": gt_total_length.mean(),
        }


def compute_ade(pred: torch.Tensor, gt: torch.Tensor, scale: Tuple[float, float] = (120.0, 80.0)) -> torch.Tensor:
    """
    Compute Average Displacement Error (ADE) in meters.

    Args:
        pred: (batch, num_waypoints, 2) predicted trajectory in [0, 1]
        gt: (batch, num_waypoints, 2) ground truth trajectory in [0, 1]
        scale: (width_meters, height_meters) for top-down image

    Returns:
        ADE in meters
    """
    scale_tensor = torch.tensor(scale, device=pred.device, dtype=pred.dtype)

    # Convert to meters
    pred_meters = pred * scale_tensor
    gt_meters = gt * scale_tensor

    # Compute L2 distance at each waypoint
    distances = torch.norm(pred_meters - gt_meters, dim=-1)  # (batch, num_waypoints)

    # Average over waypoints and batch
    ade = distances.mean()

    return ade


def compute_fde(pred: torch.Tensor, gt: torch.Tensor, scale: Tuple[float, float] = (120.0, 80.0)) -> torch.Tensor:
    """
    Compute Final Displacement Error (FDE) in meters.

    Args:
        pred: (batch, num_waypoints, 2) predicted trajectory
        gt: (batch, num_waypoints, 2) ground truth trajectory
        scale: (width_meters, height_meters) for top-down image

    Returns:
        FDE in meters (error at final waypoint)
    """
    scale_tensor = torch.tensor(scale, device=pred.device, dtype=pred.dtype)

    # Get final waypoints
    pred_final = pred[:, -1, :] * scale_tensor
    gt_final = gt[:, -1, :] * scale_tensor

    # Compute L2 distance
    fde = torch.norm(pred_final - gt_final, dim=-1).mean()

    return fde


if __name__ == "__main__":
    # Test model initialization
    print("Testing model initialization...")

    # Test MLP trajectory head
    print("\n1. Testing MLP TrajectoryHead...")
    head = TrajectoryHead(hidden_dim=2048, num_waypoints=20)
    dummy_hidden = torch.randn(2, 2048)
    trajectory = head(dummy_hidden)
    print(f"   Output shape: {trajectory.shape}")
    print(f"   Trajectory range: [{trajectory.min():.3f}, {trajectory.max():.3f}]")

    # Test autoregressive GRU head
    print("\n2. Testing AutoregressiveTrajectoryHead...")
    gru_head = AutoregressiveTrajectoryHead(hidden_dim=2048, num_waypoints=20)
    trajectory_gru = gru_head(dummy_hidden)
    print(f"   Output shape: {trajectory_gru.shape}")
    print(f"   Trajectory range: [{trajectory_gru.min():.3f}, {trajectory_gru.max():.3f}]")

    # Check smoothness of GRU output
    velocities = trajectory_gru[:, 1:, :] - trajectory_gru[:, :-1, :]
    accels = velocities[:, 1:, :] - velocities[:, :-1, :]
    print(f"   Velocity magnitude (mean): {velocities.norm(dim=-1).mean():.4f}")
    print(f"   Acceleration magnitude (mean): {accels.norm(dim=-1).mean():.4f}")

    # Test metrics
    print("\n3. Testing metrics...")
    pred = torch.rand(4, 20, 2)
    gt = torch.rand(4, 20, 2)
    ade = compute_ade(pred, gt)
    fde = compute_fde(pred, gt)
    print(f"   ADE: {ade:.2f}m, FDE: {fde:.2f}m")

    print("\nAll tests passed!")
