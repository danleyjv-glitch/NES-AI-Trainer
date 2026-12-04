from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from computer_agent.agent.action_space import Action, ActionType
from computer_agent.agent.model import VisionActionTransformer
from computer_agent.config import AgentConfig
from computer_agent.environment.desktop import DesktopEnv
from computer_agent.environment.observation import Observation, build_observation
from computer_agent.environment.powershell import PowerShellExecutor


@dataclass
class StepResult:
    observation: Any
    action: Action
    executed: bool
    step: int


class AgentLoop:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.desktop = DesktopEnv(config)
        self.ps_executor = PowerShellExecutor(config)
        self.model = VisionActionTransformer()
        self._killed = False
        self._consecutive_waits = 0

    def register_kill_switch(self, hotkey: str = "ctrl+shift+q") -> None:
        try:
            from pynput.keyboard import GlobalHotKeys

            combo = "<" + "+".join(f"<{k.strip()}>" if len(k.strip()) > 1 else k.strip() for k in hotkey.split("+")) + ">"
            # pynput expects format like '<ctrl>+<shift>+q'
            pynput_combo = "+".join(
                f"<{k.strip()}>" if k.strip() in ("ctrl", "shift", "alt", "cmd") else k.strip()
                for k in hotkey.split("+")
            )

            def on_activate() -> None:
                self._killed = True

            self._hotkey_listener = GlobalHotKeys({pynput_combo: on_activate})
            self._hotkey_listener.start()
        except ImportError:
            pass

    def run(self, task: str) -> list[StepResult]:
        results: list[StepResult] = []
        action_history: list[Action] = []
        self._consecutive_waits = 0

        for step in range(self.config.max_steps_per_task):
            if self._killed:
                break

            obs = build_observation(self.desktop, task, action_history, step)
            action = self.model.predict(obs)

            executed = self._execute_action(action)

            results.append(StepResult(
                observation=obs,
                action=action,
                executed=executed,
                step=step,
            ))
            action_history.append(action)

            if action.action_type == ActionType.WAIT:
                self._consecutive_waits += 1
                if self._consecutive_waits >= 3:
                    break
            else:
                self._consecutive_waits = 0

        return results

    def _execute_action(self, action: Action) -> bool:
        try:
            if action.action_type == ActionType.CLICK:
                self.desktop.click(action.x, action.y, action.button)
            elif action.action_type == ActionType.TYPE:
                self.desktop.type_text(action.text)
            elif action.action_type == ActionType.KEY:
                self.desktop.press_key(action.key_combo)
            elif action.action_type == ActionType.SCROLL:
                self.desktop.scroll(
                    action.x, action.y, action.scroll_direction, action.scroll_amount
                )
            elif action.action_type == ActionType.POWERSHELL:
                self.ps_executor.execute(action.powershell_command)
            elif action.action_type == ActionType.WAIT:
                time.sleep(self.config.screen_capture_interval)
            elif action.action_type == ActionType.SCREENSHOT:
                pass
            return True
        except Exception:
            return False
