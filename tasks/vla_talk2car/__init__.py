"""
VLA (Vision-Language-Action) module for Talk2Car-Trajectory.

Task: Predict trajectory waypoints from frontal/top-down images and natural language commands.
"""

from .dataset import Talk2CarTrajectoryDataset, collate_fn
from .model import Qwen25VL_VLA, TrajectoryHead, compute_ade, compute_fde

__all__ = [
    "Talk2CarTrajectoryDataset",
    "collate_fn",
    "Qwen25VL_VLA",
    "TrajectoryHead",
    "compute_ade",
    "compute_fde",
]
