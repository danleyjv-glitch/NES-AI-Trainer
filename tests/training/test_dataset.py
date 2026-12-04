import json
import torch
from pathlib import Path
from PIL import Image
from computer_agent.training.dataset import DemonstrationDataset


def test_dataset_length(tmp_path):
    demo_dir = tmp_path / "demo1"
    demo_dir.mkdir()
    Image.new("RGB", (224, 224)).save(demo_dir / "frame_0000.png")
    (demo_dir / "frame_0000.json").write_text(json.dumps({
        "action_type": "CLICK", "x": 0.5, "y": 0.5,
        "button": "left", "text": "", "key_combo": "",
        "scroll_direction": "down", "scroll_amount": 3,
        "powershell_command": ""
    }))
    (demo_dir / "metadata.json").write_text(json.dumps({
        "task": "test", "num_steps": 1,
        "screen_resolution": [224, 224], "timestamp": 0.0
    }))
    ds = DemonstrationDataset([demo_dir])
    assert len(ds) == 1


def test_dataset_getitem_shapes(tmp_path):
    demo_dir = tmp_path / "demo1"
    demo_dir.mkdir()
    Image.new("RGB", (224, 224)).save(demo_dir / "frame_0000.png")
    (demo_dir / "frame_0000.json").write_text(json.dumps({
        "action_type": "CLICK", "x": 0.5, "y": 0.5,
        "button": "left", "text": "", "key_combo": "",
        "scroll_direction": "down", "scroll_amount": 3,
        "powershell_command": ""
    }))
    (demo_dir / "metadata.json").write_text(json.dumps({
        "task": "test", "num_steps": 1,
        "screen_resolution": [224, 224], "timestamp": 0.0
    }))
    ds = DemonstrationDataset([demo_dir])
    screenshot, task_tok, hist_tok, target = ds[0]
    assert screenshot.shape == (3, 224, 224)
    assert isinstance(task_tok, torch.Tensor)
    assert isinstance(target, torch.Tensor)
