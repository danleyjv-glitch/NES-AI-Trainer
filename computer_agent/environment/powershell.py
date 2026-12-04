from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Callable

from computer_agent.agent.safety import SafetyClassifier, SafetyLevel
from computer_agent.config import AgentConfig


@dataclass
class PowerShellResult:
    stdout: str
    stderr: str
    return_code: int
    timed_out: bool
    was_confirmed: bool


def _default_confirm(command: str) -> bool:
    response = input(f"[CONFIRM] Execute destructive command?\n  {command}\n(y/N): ")
    return response.strip().lower() in ("y", "yes")


class PowerShellExecutor:
    def __init__(
        self,
        config: AgentConfig,
        confirm_callback: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config
        self.classifier = SafetyClassifier()
        self._confirm = confirm_callback or _default_confirm

    def execute(
        self,
        command: str,
        require_confirmation: bool = True,
    ) -> PowerShellResult:
        level = self.classifier.classify(command)

        if require_confirmation and self.config.safety_confirm_destructive:
            if level in (SafetyLevel.DESTRUCTIVE, SafetyLevel.UNKNOWN):
                confirmed = self._confirm(command)
                if not confirmed:
                    return PowerShellResult(
                        stdout="",
                        stderr="Command blocked: confirmation denied",
                        return_code=-1,
                        timed_out=False,
                        was_confirmed=False,
                    )

        try:
            result = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    command,
                ],
                capture_output=True,
                text=True,
                timeout=self.config.powershell_timeout,
            )
            return PowerShellResult(
                stdout=result.stdout,
                stderr=result.stderr,
                return_code=result.returncode,
                timed_out=False,
                was_confirmed=True,
            )
        except subprocess.TimeoutExpired:
            return PowerShellResult(
                stdout="",
                stderr=f"Command timed out after {self.config.powershell_timeout}s",
                return_code=-2,
                timed_out=True,
                was_confirmed=True,
            )
