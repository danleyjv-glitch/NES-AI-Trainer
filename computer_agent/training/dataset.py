from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image

from computer_agent.agent.action_space import ActionType, dict_to_action
from computer_agent.agent.model import Tokenizer
from computer_agent.environment.observation import preprocess_screenshot


class DemonstrationDataset(Dataset):
    def __init__(self, demo_dirs: list[Path]) -> None:
        self._tokenizer = Tokenizer()
        self._frames: list[tuple[Path, str, int]] = []

        for demo_dir in demo_dirs:
            demo_dir = Path(demo_dir)
            meta_path = demo_dir / "metadata.json"
            with open(meta_path) as f:
                metadata = json.load(f)
            task = metadata["task"]
            for i in range(metadata["num_steps"]):
                self._frames.append((demo_dir, task, i))

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        demo_dir, task, frame_idx = self._frames[idx]

        img = Image.open(demo_dir / f"frame_{frame_idx:04d}.png")
        screenshot = preprocess_screenshot(img)

        task_tokens = self._tokenizer.encode(task, max_len=128)

        history_parts: list[str] = []
        for i in range(max(0, frame_idx - 16), frame_idx):
            with open(demo_dir / f"frame_{i:04d}.json") as f:
                prev_action = dict_to_action(json.load(f))
            history_parts.append(prev_action.action_type.name)
        history_text = " ".join(history_parts) if history_parts else "START"
        history_tokens = self._tokenizer.encode(history_text, max_len=64)

        with open(demo_dir / f"frame_{frame_idx:04d}.json") as f:
            action_dict = json.load(f)
        action = dict_to_action(action_dict)
        target = torch.tensor(
            [float(action.action_type.value), action.x, action.y],
            dtype=torch.float32,
        )

        return screenshot, task_tokens, history_tokens, target
