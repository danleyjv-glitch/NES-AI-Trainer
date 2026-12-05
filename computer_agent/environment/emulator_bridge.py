"""External emulator bridge — play any NES ROM via screen capture + keyboard input.

Launches an external emulator (Mesen, FCEUX, Nestopia, etc.) and controls it
through the same interface the AI uses for desktop control: screenshot the
window and send keyboard presses. Supports all mappers because the real
emulator handles the hardware emulation.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import mss
    import mss.tools

    _HAS_MSS = True
except ImportError:
    _HAS_MSS = False

try:
    import pyautogui

    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0.0
    _HAS_PYAUTOGUI = True
except ImportError:
    _HAS_PYAUTOGUI = False

try:
    import ctypes
    from ctypes import wintypes

    _HAS_WIN32 = True
except ImportError:
    _HAS_WIN32 = False


# Default keyboard mappings (emulator-agnostic, most use these defaults)
DEFAULT_KEY_MAP: dict[str, str] = {
    "A": "x",
    "B": "z",
    "START": "enter",
    "SELECT": "shift",
    "UP": "up",
    "DOWN": "down",
    "LEFT": "left",
    "RIGHT": "right",
}

# Common emulator executables
KNOWN_EMULATORS: dict[str, dict] = {
    "mesen": {
        "names": ["Mesen.exe", "mesen.exe", "Mesen"],
        "args": [],  # ROM path is appended
    },
    "fceux": {
        "names": ["fceux.exe", "fceux64.exe", "FCEUX.exe"],
        "args": [],
    },
    "nestopia": {
        "names": ["nestopia.exe", "Nestopia.exe"],
        "args": [],
    },
}


@dataclass
class EmulatorConfig:
    emulator_path: str = ""
    rom_path: str = ""
    key_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KEY_MAP))
    window_title_hint: str = ""
    startup_delay: float = 3.0
    frame_delay: float = 1.0 / 30.0  # ~30 fps


def _find_window_by_title(hint: str) -> int | None:
    """Find a window handle by partial title match (Windows only)."""
    if not _HAS_WIN32:
        return None

    EnumWindows = ctypes.windll.user32.EnumWindows
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int))
    GetWindowText = ctypes.windll.user32.GetWindowTextW
    GetWindowTextLength = ctypes.windll.user32.GetWindowTextLengthW
    IsWindowVisible = ctypes.windll.user32.IsWindowVisible

    result = []
    hint_lower = hint.lower()

    def callback(hwnd, _):
        if IsWindowVisible(hwnd):
            length = GetWindowTextLength(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                GetWindowText(hwnd, buf, length + 1)
                title = buf.value
                if hint_lower in title.lower():
                    result.append((hwnd, title))
        return True

    EnumWindows(EnumWindowsProc(callback), 0)
    if result:
        return result[0][0]
    return None


def _get_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Get window client area rectangle (left, top, right, bottom)."""
    if not _HAS_WIN32:
        return None
    try:
        rect = wintypes.RECT()
        ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(rect))
        point = wintypes.POINT(0, 0)
        ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(point))
        left, top = point.x, point.y
        return (left, top, left + rect.right, top + rect.bottom)
    except Exception:
        return None


def _bring_to_front(hwnd: int) -> None:
    """Bring a window to the foreground."""
    if _HAS_WIN32:
        try:
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


class EmulatorBridge:
    """Bridge to an external NES emulator via screen capture and keyboard input."""

    def __init__(self, config: EmulatorConfig) -> None:
        if not _HAS_MSS:
            raise ImportError("mss required: pip install mss")
        if not _HAS_PYAUTOGUI:
            raise ImportError("pyautogui required: pip install pyautogui")

        self.config = config
        self._process: subprocess.Popen | None = None
        self._hwnd: int | None = None
        self._sct = mss.mss()
        self._frame_count = 0

    def start(self) -> np.ndarray:
        """Launch the emulator and return the first frame."""
        emu_path = Path(self.config.emulator_path)
        rom_path = Path(self.config.rom_path)

        if not emu_path.exists():
            raise FileNotFoundError(f"Emulator not found: {emu_path}")
        if not rom_path.exists():
            raise FileNotFoundError(f"ROM not found: {rom_path}")

        cmd = [str(emu_path)] + [str(rom_path)]
        self._process = subprocess.Popen(cmd)
        time.sleep(self.config.startup_delay)

        # Find the emulator window
        hint = self.config.window_title_hint
        if not hint:
            hint = rom_path.stem  # Try ROM filename
        self._hwnd = _find_window_by_title(hint)

        if self._hwnd is None:
            # Fallback: try emulator name
            self._hwnd = _find_window_by_title(emu_path.stem)

        if self._hwnd is not None:
            _bring_to_front(self._hwnd)

        self._frame_count = 0
        return self.capture_frame()

    def capture_frame(self) -> np.ndarray:
        """Capture the emulator window as an RGB numpy array (H, W, 3)."""
        rect = None
        if self._hwnd is not None:
            rect = _get_window_rect(self._hwnd)

        if rect:
            monitor = {
                "left": rect[0],
                "top": rect[1],
                "width": rect[2] - rect[0],
                "height": rect[3] - rect[1],
            }
        else:
            # Fallback: capture primary monitor
            monitor = self._sct.monitors[1]

        img = self._sct.grab(monitor)
        frame = np.array(img)[:, :, :3]  # BGRA -> BGR, drop alpha
        frame = frame[:, :, ::-1]  # BGR -> RGB
        return frame.copy()

    def send_action(self, buttons: list[str], hold_time: float = 0.05) -> None:
        """Press NES buttons by sending the mapped keyboard keys.

        Args:
            buttons: List of NES button names ("A", "B", "UP", "RIGHT", etc.)
            hold_time: How long to hold the keys (seconds)
        """
        if self._hwnd is not None:
            _bring_to_front(self._hwnd)
            time.sleep(0.01)

        keys = []
        for btn in buttons:
            key = self.config.key_map.get(btn.upper())
            if key:
                keys.append(key)

        if not keys:
            time.sleep(hold_time)
            return

        # Press all keys simultaneously
        for k in keys:
            pyautogui.keyDown(k)
        time.sleep(hold_time)
        for k in keys:
            pyautogui.keyUp(k)

        self._frame_count += 1

    def send_action_index(self, action_idx: int) -> None:
        """Send an action by SIMPLE_MOVEMENT index.

        0=NOOP, 1=right, 2=right+A, 3=right+B, 4=right+A+B, 5=A, 6=left
        """
        action_map: dict[int, list[str]] = {
            0: [],
            1: ["RIGHT"],
            2: ["RIGHT", "A"],
            3: ["RIGHT", "B"],
            4: ["RIGHT", "A", "B"],
            5: ["A"],
            6: ["LEFT"],
        }
        buttons = action_map.get(action_idx, [])
        self.send_action(buttons)

    def step(self, action_idx: int) -> np.ndarray:
        """Take one step: send action, wait, capture frame."""
        self.send_action_index(action_idx)
        time.sleep(self.config.frame_delay)
        return self.capture_frame()

    @property
    def is_running(self) -> bool:
        if self._process is None:
            return False
        return self._process.poll() is None

    def close(self) -> None:
        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None
        self._hwnd = None

    def __enter__(self) -> EmulatorBridge:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@dataclass
class ExternalNESObservation:
    """Observation from an external emulator."""
    frame: np.ndarray  # (H, W, 3) uint8 RGB
    step_count: int
    is_running: bool
