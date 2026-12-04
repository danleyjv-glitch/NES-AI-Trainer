from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from pydantic import BaseModel


class AgentConfig(BaseModel):
    seed: int = 42
    screen_capture_interval: float = 0.1
    max_steps_per_task: int = 500
    powershell_timeout: int = 30
    model_checkpoint_path: Path | None = None
    device: str = "cpu"
    training_server_host: str | None = None
    training_server_port: int = 5555
    safety_confirm_destructive: bool = True
    gemini_api_key: str | None = None
    groq_api_key: str | None = None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def detect_hardware() -> dict[str, Any]:
    import mss

    with mss.MSS() as sct:
        monitor = sct.monitors[1]
        screen_resolution = (monitor["width"], monitor["height"])

    return {
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "screen_resolution": screen_resolution,
    }
