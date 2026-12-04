from unittest.mock import patch
from computer_agent.api_fallback.planner_api import PlannerAPI, APIProvider
from computer_agent.config import AgentConfig


def test_no_api_keys_returns_empty():
    cfg = AgentConfig(gemini_api_key=None, groq_api_key=None)
    api = PlannerAPI(cfg)
    steps = api.plan_task("open notepad")
    assert steps == []
    assert api.last_provider == APIProvider.NONE


def test_plan_task_returns_list():
    cfg = AgentConfig(gemini_api_key="test")
    api = PlannerAPI(cfg)
    with patch.object(api, "_call_gemini", return_value=["step 1", "step 2"]):
        steps = api.plan_task("open notepad")
        assert len(steps) == 2
        assert api.last_provider == APIProvider.GEMINI


def test_gemini_fallback_to_groq():
    cfg = AgentConfig(gemini_api_key="test", groq_api_key="test")
    api = PlannerAPI(cfg)
    with patch.object(api, "_call_gemini", side_effect=Exception("quota")):
        with patch.object(api, "_call_groq", return_value=["step 1"]):
            steps = api.plan_task("open notepad")
            assert len(steps) == 1
            assert api.last_provider == APIProvider.GROQ


def test_get_powershell_command():
    cfg = AgentConfig(gemini_api_key="test")
    api = PlannerAPI(cfg)
    with patch.object(api, "_call_gemini", return_value="Get-Process"):
        cmd = api.get_powershell_command("list running processes")
        assert cmd == "Get-Process"
