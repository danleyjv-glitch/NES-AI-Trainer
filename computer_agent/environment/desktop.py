from __future__ import annotations

import mss
import numpy as np
import pyautogui
from PIL import Image

from computer_agent.config import AgentConfig

pyautogui.FAILSAFE = True


class DesktopEnv:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self._sct = mss.MSS()
        monitor = self._sct.monitors[1]
        self._width = monitor["width"]
        self._height = monitor["height"]

    def get_screen_resolution(self) -> tuple[int, int]:
        return (self._width, self._height)

    def capture_screenshot(self) -> Image.Image:
        monitor = self._sct.monitors[1]
        sct_img = self._sct.grab(monitor)
        return Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")

    def denormalize(self, x: float, y: float) -> tuple[int, int]:
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        px = int(x * self._width)
        py = int(y * self._height)
        px = max(0, min(px, self._width))
        py = max(0, min(py, self._height))
        return (px, py)

    def move_mouse(self, x: float, y: float) -> None:
        px, py = self.denormalize(x, y)
        pyautogui.moveTo(px, py)

    def click(self, x: float, y: float, button: str = "left") -> None:
        px, py = self.denormalize(x, y)
        pyautogui.click(px, py, button=button)

    def double_click(self, x: float, y: float) -> None:
        px, py = self.denormalize(x, y)
        pyautogui.doubleClick(px, py)

    def type_text(self, text: str) -> None:
        pyautogui.typewrite(text, interval=0.02)

    def press_key(self, key_combo: str) -> None:
        keys = [k.strip() for k in key_combo.split("+")]
        if len(keys) == 1:
            pyautogui.press(keys[0])
        else:
            pyautogui.hotkey(*keys)

    def scroll(
        self,
        x: float,
        y: float,
        direction: str = "down",
        amount: int = 3,
    ) -> None:
        px, py = self.denormalize(x, y)
        clicks = amount if direction == "up" else -amount
        pyautogui.scroll(clicks, px, py)
