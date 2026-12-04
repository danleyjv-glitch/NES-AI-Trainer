from computer_agent.agent.safety import SafetyClassifier, SafetyLevel


def test_safe_commands():
    sc = SafetyClassifier()
    assert sc.classify("Get-Process") == SafetyLevel.SAFE
    assert sc.classify("Test-Path C:\\temp") == SafetyLevel.SAFE
    assert sc.classify("Get-ChildItem") == SafetyLevel.SAFE
    assert sc.classify("Measure-Object") == SafetyLevel.SAFE
    assert sc.classify("Select-Object Name") == SafetyLevel.SAFE
    assert sc.classify("Format-Table") == SafetyLevel.SAFE
    assert sc.classify("ConvertTo-Json") == SafetyLevel.SAFE
    assert sc.classify("Write-Output 'hello'") == SafetyLevel.SAFE
    assert sc.classify("Where-Object { $_.Name -eq 'test' }") == SafetyLevel.SAFE
    assert sc.classify("Sort-Object Name") == SafetyLevel.SAFE


def test_destructive_commands():
    sc = SafetyClassifier()
    assert sc.classify("Remove-Item C:\\important") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Stop-Service sshd") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Set-ExecutionPolicy Unrestricted") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Restart-Computer") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Clear-Content file.txt") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Uninstall-Package foo") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Disable-NetAdapter") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("New-Item -Force test.txt") == SafetyLevel.DESTRUCTIVE


def test_dangerous_patterns():
    sc = SafetyClassifier()
    assert sc.classify("rm -rf /") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("del C:\\Windows\\*") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("rmdir /s /q C:\\temp") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("shutdown /s") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("format C:") == SafetyLevel.DESTRUCTIVE


def test_force_flag_always_destructive():
    sc = SafetyClassifier()
    assert sc.classify("Get-Item -Force test.txt") == SafetyLevel.DESTRUCTIVE


def test_registry_always_destructive():
    sc = SafetyClassifier()
    assert sc.classify("Set-ItemProperty -Path HKLM:\\SOFTWARE\\test") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("New-ItemProperty HKCU:\\SOFTWARE\\test") == SafetyLevel.DESTRUCTIVE


def test_unknown_commands():
    sc = SafetyClassifier()
    assert sc.classify("some-unknown-binary --delete-all") == SafetyLevel.UNKNOWN


def test_empty_command():
    sc = SafetyClassifier()
    assert sc.classify("") == SafetyLevel.SAFE
    assert sc.classify("   ") == SafetyLevel.SAFE
