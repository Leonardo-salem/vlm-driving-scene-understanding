#!/usr/bin/env python3
"""
Dataset class for Action data that loads directly from parquet.
Handles numpy arrays of image paths (5 sequential frames per question).
"""
from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Any
import os


@dataclass
class ChatSample:
    messages: List[Dict[str, Any]]
    answer_text: str


class ActionDataset:
    """
    Dataset for Action training data.

    Action data structure:
    - images: numpy array of 5 sequential frame paths
    - question: driving behavior question
    - answer: reasoning about action

    We use the middle frame (index 2) as the representative image.
    """

    def __init__(self, parquet_path: str, base_path: str = "/data2",
                 system_prompt: str = "Answer concisely."):
        """
        Args:
            parquet_path: Path to Action parquet file
            base_path: Base directory for image paths (default: /data/lingoqa)
            system_prompt: System prompt for the model
        """
        print(f"Loading Action dataset from {parquet_path}...")
        self.df = pd.read_parquet(parquet_path)
        self.base_path = base_path
        self.system_prompt = system_prompt
        print(f"✓ Loaded {len(self.df)} Action samples")

        # Verify first sample has correct structure
        first_images = self.df.iloc[0]['images']
        print(f"  Sample image field type: {type(first_images)}")
        print(f"  Sample image field length: {len(first_images) if hasattr(first_images, '__len__') else 'N/A'}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]

        # Handle images field - it's a numpy array of 5 paths
        images = row['images']

        # Use middle frame (index 2 out of 0-4) as representative image
        if isinstance(images, (list, tuple)) or hasattr(images, '__getitem__'):
            # Select middle frame
            image_path = images[2]
        else:
            # Fallback: treat as single path
            image_path = str(images)

        # Ensure absolute path
        if not image_path.startswith('/'):
            image_path = os.path.join(self.base_path, image_path)

        # Build messages in Qwen2.5-VL format
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": row['question']}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": row['answer']}]
            }
        ]

        return {"messages": messages, "answer_text": row['answer']}
