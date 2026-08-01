"""
Text-Based VLA for Talk2Car-Trajectory

Simplified approach: VLM directly generates trajectory as text.
No separate action head needed!
"""

from .dataset import (
    Talk2CarTrajectoryTextDataset,
    collate_fn,
    parse_trajectory_text,
)

from .model import (
    Qwen25VL_TextTrajectory,
    compute_ade,
    compute_fde,
    compute_metrics_batch,
)

__all__ = [
    "Talk2CarTrajectoryTextDataset",
    "collate_fn", 
    "parse_trajectory_text",
    "Qwen25VL_TextTrajectory",
    "compute_ade",
    "compute_fde",
    "compute_metrics_batch",
]
