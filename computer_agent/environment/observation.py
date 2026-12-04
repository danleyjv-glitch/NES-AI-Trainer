from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from PIL import Image

from computer_agent.agent.action_space import Action
from computer_agent.environment.desktop import DesktopEnv


@dataclass
class Observation:
    screenshot: torch.Tensor
    task_description: str
    action_history: list[Action]
    step_number: int
    timestamp: float


def preprocess_screenshot(
    img: Image.Image,
    target_size: tuple[int, int] = (224, 224),
) -> torch.Tensor:
    tw, th = target_size
    w, h = img.size
    scale = min(tw / w, th / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    img_resized = img.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("RGB", (tw, th), (0, 0, 0))
    paste_x = (tw - new_w) // 2
    paste_y = (th - new_h) // 2
    canvas.paste(img_resized, (paste_x, paste_y))

    import numpy as np

    arr = np.array(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return tensor


def build_observation(
    desktop: DesktopEnv,
    task: str,
    history: list[Action],
    step: int,
) -> Observation:
    screenshot = desktop.capture_screenshot()
    tensor = preprocess_screenshot(screenshot)
    return Observation(
        screenshot=tensor,
        task_description=task,
        action_history=list(history),
        step_number=step,
        timestamp=time.time(),
    )
