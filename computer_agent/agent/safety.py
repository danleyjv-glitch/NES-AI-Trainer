from __future__ import annotations

import re
from enum import Enum


class SafetyLevel(Enum):
    SAFE = "safe"
    DESTRUCTIVE = "destructive"
    UNKNOWN = "unknown"


SAFE_PREFIXES = (
    "Get-", "Test-", "Measure-", "Select-", "Format-",
    "ConvertTo-", "ConvertFrom-", "Out-", "Write-Output",
    "Write-Host", "Where-Object", "Sort-Object", "Group-Object",
)

DESTRUCTIVE_PREFIXES = (
    "Remove-", "Stop-", "Set-", "New-", "Restart-",
    "Clear-", "Uninstall-", "Disable-", "Enable-", "Rename-", "Move-",
)

DESTRUCTIVE_PATTERNS = re.compile(
    r"""
    -Force
    | HKLM:\\
    | HKCU:\\
    | \brm\s
    | \bdel\s
    | \brmdir\b
    | \bformat\s
    | \bshutdown\b
    | Restart-Computer
    """,
    re.IGNORECASE | re.VERBOSE,
)


class SafetyClassifier:
    def classify(self, command: str) -> SafetyLevel:
        stripped = command.strip()
        if not stripped:
            return SafetyLevel.SAFE

        if DESTRUCTIVE_PATTERNS.search(stripped):
            return SafetyLevel.DESTRUCTIVE

        first_token = stripped.split()[0]

        for prefix in DESTRUCTIVE_PREFIXES:
            if first_token.lower().startswith(prefix.lower()):
                return SafetyLevel.DESTRUCTIVE

        for prefix in SAFE_PREFIXES:
            if first_token.lower().startswith(prefix.lower()):
                return SafetyLevel.SAFE

        return SafetyLevel.UNKNOWN
