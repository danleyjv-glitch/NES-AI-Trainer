from __future__ import annotations

import warnings
from enum import Enum
from typing import Any

from computer_agent.config import AgentConfig


class APIProvider(Enum):
    GEMINI = "gemini"
    GROQ = "groq"
    NONE = "none"


PLAN_SYSTEM_PROMPT = (
    "You are a task planner for a computer agent. "
    "Break tasks into concrete steps. "
    "Respond with one step per line, no numbering."
)

PS_SYSTEM_PROMPT = (
    "You are a PowerShell expert. Given a task description, "
    "respond with a single PowerShell command. No explanation, no markdown."
)


class PlannerAPI:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.last_provider = APIProvider.NONE

    def plan_task(self, task: str, context: str = "") -> list[str]:
        prompt = f"Task: {task}"
        if context:
            prompt += f"\nContext: {context}"

        if self.config.gemini_api_key:
            try:
                result = self._call_gemini(prompt, system=PLAN_SYSTEM_PROMPT)
                if result is not None:
                    self.last_provider = APIProvider.GEMINI
                    if isinstance(result, list):
                        return result
                    return [line.strip() for line in str(result).split("\n") if line.strip()]
            except Exception:
                pass

        if self.config.groq_api_key:
            try:
                result = self._call_groq(prompt, system=PLAN_SYSTEM_PROMPT)
                if result is not None:
                    self.last_provider = APIProvider.GROQ
                    if isinstance(result, list):
                        return result
                    return [line.strip() for line in str(result).split("\n") if line.strip()]
            except Exception:
                pass

        self.last_provider = APIProvider.NONE
        warnings.warn("No API available for planning", stacklevel=2)
        return []

    def get_powershell_command(self, task: str, context: str = "") -> str:
        prompt = f"Task: {task}"
        if context:
            prompt += f"\nContext: {context}"

        if self.config.gemini_api_key:
            try:
                result = self._call_gemini(prompt, system=PS_SYSTEM_PROMPT)
                if result is not None:
                    self.last_provider = APIProvider.GEMINI
                    return str(result).strip()
            except Exception:
                pass

        if self.config.groq_api_key:
            try:
                result = self._call_groq(prompt, system=PS_SYSTEM_PROMPT)
                if result is not None:
                    self.last_provider = APIProvider.GROQ
                    return str(result).strip()
            except Exception:
                pass

        self.last_provider = APIProvider.NONE
        warnings.warn("No API available for command generation", stacklevel=2)
        return ""

    def _call_gemini(self, prompt: str, system: str = "") -> Any:
        import google.generativeai as genai

        genai.configure(api_key=self.config.gemini_api_key)
        model = genai.GenerativeModel(
            "gemini-2.0-flash",
            system_instruction=system,
        )
        response = model.generate_content(prompt)
        return response.text

    def _call_groq(self, prompt: str, system: str = "") -> Any:
        from groq import Groq

        client = Groq(api_key=self.config.groq_api_key)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content
