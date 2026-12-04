from unittest.mock import patch, MagicMock
from PIL import Image
from computer_agent.environment.desktop import DesktopEnv
from computer_agent.config import AgentConfig


def test_screen_resolution():
    env = DesktopEnv(AgentConfig())
    w, h = env.get_screen_resolution()
    assert w > 0 and h > 0


def test_capture_screenshot():
    env = DesktopEnv(AgentConfig())
    img = env.capture_screenshot()
    assert isinstance(img, Image.Image)
    assert img.size[0] > 0 and img.size[1] > 0


def test_denormalize():
    env = DesktopEnv(AgentConfig())
    w, h = env.get_screen_resolution()
    px, py = env.denormalize(0.5, 0.5)
    assert px == w // 2
    assert py == h // 2


def test_denormalize_clamps():
    env = DesktopEnv(AgentConfig())
    w, h = env.get_screen_resolution()
    px, py = env.denormalize(1.5, -0.5)
    assert 0 <= px <= w
    assert 0 <= py <= h


@patch("computer_agent.environment.desktop.pyautogui")
def test_click_calls_pyautogui(mock_pag):
    env = DesktopEnv(AgentConfig())
    env.click(0.5, 0.5)
    mock_pag.click.assert_called_once()


@patch("computer_agent.environment.desktop.pyautogui")
def test_type_text(mock_pag):
    env = DesktopEnv(AgentConfig())
    env.type_text("hello")
    mock_pag.typewrite.assert_called_once_with("hello", interval=0.02)
