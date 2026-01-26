from __future__ import annotations
import csv
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class ChatSample:
    messages: List[Dict[str, Any]]
    answer_text: str

class LingoQADataset:
    def __init__(self, index_csv: str, system_prompt: str = "Answer concisely."):
        self.rows = list(csv.DictReader(open(index_csv)))
        self.system_prompt = system_prompt

    def __len__(self): return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        
        
        # Determine the media path - use image_path for training, video_path for evaluation
        if "image_path" in r and r["image_path"] and r["image_path"].strip():
            # Training data uses image_path - already has full absolute path
            image_path = r["image_path"].strip()
            media = {"type": "image", "image": image_path}
        elif "video_path" in r and r["video_path"] and r["video_path"].strip():
            # Evaluation data uses video_path (which are actually images)
            image_path = r["video_path"].strip()
            # These are image paths, not videos
            media = {"type": "image", "image": image_path}
        else:
            raise KeyError(f"Row {i} must contain valid image_path or video_path. Got: image_path={r.get('image_path')}, video_path={r.get('video_path')}")

        # Build messages with correct format for process_vision_info
        messages = [
            {
                "role": "system", 
                "content": [{"type": "text", "text": self.system_prompt}]
            },
            {
                "role": "user", 
                "content": [
                    media,  # This already has {"type": "image", "image": path}
                    {"type": "text", "text": r["question"]}
                ]
            },
            {
                "role": "assistant", 
                "content": [{"type": "text", "text": r["answer"]}]
            },
        ]
        return {"messages": messages, "answer_text": r["answer"]}