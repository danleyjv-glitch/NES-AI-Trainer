import subprocess
import sys


def test_gym_deprecation_notice_is_not_printed():
    code = "import computer_agent.environment.ram_env; import nes_py, gym_super_mario_bros"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "unmaintained" not in out.stderr + out.stdout
