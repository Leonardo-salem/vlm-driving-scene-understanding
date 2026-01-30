"""
Evaluation-specific dataset utilities
"""

import torch
from typing import List, Dict, Any

def collate_fn_eval(batch, processor):
    """
    Custom collate function for EVALUATION
    CRITICAL: Only includes system + user messages, NOT the assistant response!
    """
    images = [item["image"] for item in batch]

    # For evaluation, only use system and user messages (not assistant!)
    messages_list = []
    for item in batch:
        # Only take first 2 messages (system + user), exclude assistant response
        eval_messages = item["messages"][:2]
        messages_list.append(eval_messages)

    # Apply chat template WITH generation prompt
    texts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in messages_list
    ]

    # Process
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    )

    # Add ground truth for metric computation (but NOT in the input!)
    inputs["command_tokens"] = [item.get("command_token", "") for item in batch]
    inputs["ground_truth_bboxes"] = torch.tensor([item.get("bbox", [0, 0, 0, 0]) for item in batch])

    return inputs