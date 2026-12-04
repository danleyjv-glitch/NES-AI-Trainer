from computer_agent.environment.powershell import PowerShellExecutor, PowerShellResult
from computer_agent.config import AgentConfig


def test_execute_safe_command():
    ps = PowerShellExecutor(AgentConfig())
    result = ps.execute("Write-Output 'hello'")
    assert result.return_code == 0
    assert "hello" in result.stdout
    assert result.timed_out is False
    assert result.was_confirmed is True


def test_execute_returns_stderr():
    ps = PowerShellExecutor(AgentConfig(), confirm_callback=lambda cmd: True)
    result = ps.execute("Write-Error 'oops' 2>&1")
    assert "oops" in result.stdout or "oops" in result.stderr


def test_timeout():
    cfg = AgentConfig(powershell_timeout=2)
    ps = PowerShellExecutor(cfg, confirm_callback=lambda cmd: True)
    result = ps.execute("Start-Sleep -Seconds 30")
    assert result.timed_out is True


def test_destructive_without_confirmation_blocked():
    cfg = AgentConfig(safety_confirm_destructive=True)
    ps = PowerShellExecutor(cfg, confirm_callback=lambda cmd: False)
    result = ps.execute("Remove-Item C:\\nonexistent_path_12345")
    assert result.was_confirmed is False
    assert result.return_code == -1


def test_destructive_with_confirmation_allowed():
    cfg = AgentConfig(safety_confirm_destructive=True)
    ps = PowerShellExecutor(cfg, confirm_callback=lambda cmd: True)
    result = ps.execute("Write-Output 'safe'")
    assert result.was_confirmed is True
    assert "safe" in result.stdout


def test_safe_command_skips_confirmation():
    call_count = 0

    def should_not_be_called(cmd: str) -> bool:
        nonlocal call_count
        call_count += 1
        return True

    cfg = AgentConfig(safety_confirm_destructive=True)
    ps = PowerShellExecutor(cfg, confirm_callback=should_not_be_called)
    ps.execute("Get-Date")
    assert call_count == 0
