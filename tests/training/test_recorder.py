import json
from pathlib import Path
from PIL import Image
from unittest.mock import MagicMock
from computer_agent.training.recorder import DemonstrationRecorder, load_demonstration
from computer_agent.agent.action_space import Action, ActionType


def test_record_and_load(tmp_path):
    recorder = DemonstrationRecorder()
    recorder.desktop = MagicMock()
    recorder.desktop.capture_screenshot.return_value = Image.new("RGB", (1920, 1080))
    recorder.desktop.get_screen_resolution.return_value = (1920, 1080)
    recorder.start_recording("test task", tmp_path / "demo1")
    recorder.record_action(Action(action_type=ActionType.CLICK, x=0.5, y=0.5))
    recorder.record_action(Action(action_type=ActionType.TYPE, text="hello"))
    demo_path = recorder.stop_recording()
    assert demo_path.exists()
    assert (demo_path / "metadata.json").exists()
    frames = load_demonstration(demo_path)
    assert len(frames) == 2
    assert isinstance(frames[0][0], Image.Image)
    assert isinstance(frames[0][1], Action)
    assert frames[1][1].text == "hello"


def test_metadata_saved(tmp_path):
    recorder = DemonstrationRecorder()
    recorder.desktop = MagicMock()
    recorder.desktop.capture_screenshot.return_value = Image.new("RGB", (100, 100))
    recorder.desktop.get_screen_resolution.return_value = (100, 100)
    recorder.start_recording("open calc", tmp_path / "demo2")
    recorder.record_action(Action(action_type=ActionType.WAIT))
    recorder.stop_recording()
    meta = json.loads((tmp_path / "demo2" / "metadata.json").read_text())
    assert meta["task"] == "open calc"
    assert meta["num_steps"] == 1
    assert "screen_resolution" in meta
