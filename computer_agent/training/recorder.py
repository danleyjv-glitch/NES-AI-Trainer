from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image

from computer_agent.agent.action_space import Action, action_to_dict, dict_to_action
from computer_agent.config import AgentConfig
from computer_agent.environment.desktop import DesktopEnv


class DemonstrationRecorder:
    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self.desktop = DesktopEnv(self.config)
        self._save_dir: Path | None = None
        self._task: str = ""
        self._frame_count: int = 0
        self._start_time: float = 0.0
        self._recording: bool = False

    def start_recording(self, task: str, save_dir: Path) -> None:
        self._save_dir = Path(save_dir)
        self._save_dir.mkdir(parents=True, exist_ok=True)
        self._task = task
        self._frame_count = 0
        self._start_time = time.time()
        self._recording = True

    def record_action(self, action: Action) -> None:
        if not self._recording or self._save_dir is None:
            return

        screenshot = self.desktop.capture_screenshot()
        frame_name = f"frame_{self._frame_count:04d}"
        screenshot.save(self._save_dir / f"{frame_name}.png")

        action_dict = action_to_dict(action)
        with open(self._save_dir / f"{frame_name}.json", "w") as f:
            json.dump(action_dict, f, indent=2)

        self._frame_count += 1

    def stop_recording(self) -> Path:
        assert self._save_dir is not None
        resolution = self.desktop.get_screen_resolution()
        metadata = {
            "task": self._task,
            "timestamp": self._start_time,
            "screen_resolution": list(resolution),
            "num_steps": self._frame_count,
            "duration": time.time() - self._start_time,
        }
        with open(self._save_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        self._recording = False
        return self._save_dir


def load_demonstration(demo_dir: Path) -> list[tuple[Image.Image, Action]]:
    demo_dir = Path(demo_dir)
    with open(demo_dir / "metadata.json") as f:
        metadata = json.load(f)

    frames: list[tuple[Image.Image, Action]] = []
    for i in range(metadata["num_steps"]):
        frame_name = f"frame_{i:04d}"
        img = Image.open(demo_dir / f"{frame_name}.png")
        with open(demo_dir / f"{frame_name}.json") as f:
            action_dict = json.load(f)
        action = dict_to_action(action_dict)
        frames.append((img, action))
    return frames
