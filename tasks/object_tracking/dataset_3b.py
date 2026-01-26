"""
Dataset wrapper for 3B model training/evaluation.
Extends ReferKITTITrackingDatasetFixed with num_frames override capability.

This allows:
- Training with 5 frames (matching TempRMOT baseline)
- Evaluation with 8 frames (matching TempRMOT testing protocol)
"""

from typing import Optional
from tasks.object_tracking.dataset_fixed import ReferKITTITrackingDatasetFixed


class ReferKITTIDataset3B(ReferKITTITrackingDatasetFixed):
    """
    Dataset for 3B model with num_frames override support.

    This wrapper allows using different num_frames than config default,
    which is needed for fair comparison with TempRMOT baseline:
    - Training: 5 frames (hist_len=5)
    - Testing: 8 frames (hist_len=8)
    """

    def __init__(
        self,
        config,
        split: str = 'train',
        processor: Optional = None,
        include_all_objects: bool = True,
        num_frames_override: Optional[int] = None  # Override num_frames
    ):
        # Call parent init
        super().__init__(
            config=config,
            split=split,
            processor=processor,
            include_all_objects=include_all_objects
        )

        # Override num_frames if specified
        if num_frames_override is not None:
            self.num_frames = num_frames_override
            print(f"[3B Dataset] Overriding num_frames: {config.num_frames} -> {num_frames_override}")
