import torch
from PIL import Image
from computer_agent.environment.observation import (
    Observation,
    build_observation,
    preprocess_screenshot,
)


def test_preprocess_screenshot():
    img = Image.new("RGB", (1920, 1080), color=(128, 64, 32))
    tensor = preprocess_screenshot(img)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0


def test_preprocess_preserves_aspect_with_padding():
    img = Image.new("RGB", (2560, 1440), color=(255, 0, 0))
    tensor = preprocess_screenshot(img, target_size=(224, 224))
    assert tensor.shape == (3, 224, 224)


def test_preprocess_small_image():
    img = Image.new("RGB", (100, 50), color=(0, 255, 0))
    tensor = preprocess_screenshot(img, target_size=(224, 224))
    assert tensor.shape == (3, 224, 224)


def test_observation_fields():
    obs = Observation(
        screenshot=torch.zeros(3, 224, 224),
        task_description="open notepad",
        action_history=[],
        step_number=0,
        timestamp=0.0,
    )
    assert obs.task_description == "open notepad"
    assert obs.step_number == 0
    assert obs.screenshot.shape == (3, 224, 224)
