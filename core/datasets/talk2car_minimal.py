"""
Minimal Talk2Car dataset implementation extracted from the original Talk2Car repository.
Only includes essential components needed for the object referral task.
"""

import json
import os.path as osp
from typing import List, Dict

class Command:
    """Minimal Command class for Talk2Car dataset"""
    def __init__(
        self,
        scene_token: str,
        frame_token: str,
        command: str,
        command_token: str,
        referred_box_2d: list,
        t2c_image_name: str,
        **kwargs  # Ignore other fields we don't need
    ):
        self.scene_token = scene_token
        self.frame_token = frame_token
        self.command = command
        self.command_token = command_token
        self.referred_box_2d = referred_box_2d
        self.t2c_image_name = t2c_image_name

    def get_command_token(self):
        return self.command_token

    def get_2d_bbox(self):
        return self.referred_box_2d


class Talk2CarSlim:
    """Minimal Talk2Car dataset loader"""
    def __init__(self, split: str, root: str, **kwargs):
        self.version = split
        self.commands_root = root
        self.commands = []
        self._load_commands()

    def _load_commands(self):
        """Load commands from JSON files"""
        with open(osp.join(self.commands_root, "commands", f"{self.version}_commands.json")) as f:
            data = json.load(f)
        
        for cmd_data in data["commands"]:
            cmd = Command(
                scene_token=cmd_data["scene_token"],
                frame_token=cmd_data["sample_token"],
                command=cmd_data["command"],
                command_token=cmd_data["command_token"],
                referred_box_2d=cmd_data.get("2d_box", None),
                t2c_image_name=cmd_data["t2c_img"]
            )
            self.commands.append(cmd)

    def __len__(self):
        return len(self.commands)


def get_talk2car_class(root, split, slim=True, **kwargs):
    """Factory function to get Talk2Car dataset"""
    if not slim:
        raise NotImplementedError("Full Talk2Car with nuScenes not implemented in minimal version")
    return Talk2CarSlim(split=split, root=root)
