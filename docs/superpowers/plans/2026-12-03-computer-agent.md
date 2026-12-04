# Computer Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a custom Vision-Action Transformer agent that has full autonomous control of a Windows computer — screen understanding, mouse/keyboard input, PowerShell execution — trainable from scratch on collected demonstrations and reinforcement learning.

**Architecture:** A modular agent with four layers: environment (screen capture, input simulation, PowerShell), agent (custom VisionActionTransformer model, action space, safety gates), training (demonstration recording, supervised fine-tuning, RL via GRPO), and evaluation (scripted benchmarks, metrics). The model is a ~150M param vision-action transformer: EfficientNet-B0 vision encoder → cross-attention fusion with a context transformer → action-type head + per-type sub-heads (coordinates, text tokens, PowerShell tokens). CPU inference on the main machine; training offloads to a gaming desktop with RTX 4060+ via a simple training server.

**Tech Stack:** Python 3.11+, PyTorch 2.x, torchvision (EfficientNet-B0), pyautogui + pynput (input simulation), mss (fast screenshots), Pillow, pydantic, tensorboard. Optional: google-generativeai (Gemini free tier fallback), groq (free tier fallback).

**Spec:** `docs/superpowers/specs/2026-12-03-computer-agent-design.md` (the brainstorming conversation serves as spec for this plan)

## Global Constraints

- Python 3.11+ with strict type hints throughout
- PyTorch for all model code — no TensorFlow, no JAX
- CPU-first inference; GPU training via network offload to RTX 4060+ machine
- All configs via pydantic BaseModel, no raw dicts for configuration
- Reproducible seeding: `random`, `numpy`, `torch` seeded from a single config value
- PowerShell destructive commands MUST be confirmed before execution — never auto-execute
- No hardcoded screen resolutions — detect at runtime
- mss for screenshots (faster than pyautogui's screenshot)
- All training artifacts (checkpoints, logs, datasets) under `data/` which is gitignored

## Review Focus

1. **PowerShell injection via model output** — the model generates PowerShell commands as free text; a malformed or adversarial command could damage the system. Every command must pass through the safety classifier before execution, and the classifier must fail-closed (unknown = confirm).
2. **Screenshot resolution mismatch** — model trains on one resolution, inference runs on another. Coordinate predictions must be normalized to [0,1] and denormalized at action time, never stored as absolute pixels.
3. **Runaway agent loop** — model predicts actions in a loop with no human present. A maximum steps-per-task limit and a global kill switch (hotkey) must exist and be tested.
4. **Training data with sensitive content** — screenshots may contain passwords, tokens, personal data. The recorder must warn before starting and the dataset must support redaction/deletion of specific frames.
5. **Subprocess hang** — PowerShell commands that hang (e.g., waiting for input) must be killed after a configurable timeout, not block the agent loop forever.

---

### Task 1: Project Scaffold and Configuration

**Files:**
- Create: `computer_agent/__init__.py`
- Create: `computer_agent/config.py`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `tests/__init__.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing (first task)
- Produces: `AgentConfig` pydantic model with fields: `seed: int = 42`, `screen_capture_interval: float = 0.1`, `max_steps_per_task: int = 500`, `powershell_timeout: int = 30`, `model_checkpoint_path: Path | None = None`, `device: str = "cpu"`, `training_server_host: str | None = None`, `training_server_port: int = 5555`, `safety_confirm_destructive: bool = True`, `gemini_api_key: str | None = None`, `groq_api_key: str | None = None`. Also `seed_everything(seed: int) -> None` and `detect_hardware() -> dict[str, Any]`.

- [ ] **Step 1: Write failing test for config**

```python
# tests/test_config.py
from computer_agent.config import AgentConfig, seed_everything, detect_hardware

def test_default_config():
    cfg = AgentConfig()
    assert cfg.seed == 42
    assert cfg.device == "cpu"
    assert cfg.safety_confirm_destructive is True
    assert cfg.max_steps_per_task == 500

def test_config_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = AgentConfig(gemini_api_key="test-key")
    assert cfg.gemini_api_key == "test-key"

def test_seed_everything():
    seed_everything(123)
    import torch, numpy as np, random
    a = torch.rand(3)
    seed_everything(123)
    b = torch.rand(3)
    assert torch.equal(a, b)

def test_detect_hardware():
    hw = detect_hardware()
    assert "cpu_count" in hw
    assert "ram_gb" in hw
    assert "gpu_available" in hw
    assert isinstance(hw["screen_resolution"], tuple)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL with ModuleNotFoundError

- [ ] **Step 3: Create `requirements.txt`**

```
torch>=2.0.0
torchvision>=0.15.0
pyautogui>=0.9.54
pynput>=1.7.6
mss>=9.0.0
Pillow>=10.0.0
pydantic>=2.0.0
tensorboard>=2.14.0
numpy>=1.24.0
psutil>=5.9.0
pytest>=7.4.0
```

- [ ] **Step 4: Create `.gitignore`**

Include: `data/`, `*.pth`, `*.ckpt`, `__pycache__/`, `.env`, `runs/`, `*.egg-info/`

- [ ] **Step 5: Implement `AgentConfig`, `seed_everything`, `detect_hardware` in `computer_agent/config.py`**

`AgentConfig` is a `pydantic.BaseModel` with the fields from Interfaces. `seed_everything` sets `random.seed`, `np.random.seed`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`. `detect_hardware` uses `psutil` for CPU/RAM, `torch.cuda.is_available()` for GPU, and `mss` to get primary monitor resolution.

- [ ] **Step 6: Run tests to verify they pass**

Run: `python -m pytest tests/test_config.py -v`
Expected: all 4 PASS

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat: project scaffold with config, hardware detection, and seeding"
```

---

### Task 2: Action Space Definition

**Files:**
- Create: `computer_agent/agent/__init__.py`
- Create: `computer_agent/agent/action_space.py`
- Create: `tests/agent/__init__.py`
- Create: `tests/agent/test_action_space.py`

**Interfaces:**
- Consumes: nothing
- Produces: `ActionType` enum (`CLICK`, `TYPE`, `KEY`, `SCROLL`, `POWERSHELL`, `WAIT`, `SCREENSHOT`). `Action` pydantic model with `action_type: ActionType`, `x: float = 0.0` (normalized 0-1), `y: float = 0.0` (normalized 0-1), `button: str = "left"`, `text: str = ""`, `key_combo: str = ""`, `scroll_direction: str = "down"`, `scroll_amount: int = 3`, `powershell_command: str = ""`. Functions: `encode_action(action: Action) -> torch.Tensor`, `decode_action(tensor: torch.Tensor, screen_w: int, screen_h: int) -> Action`, `action_to_dict(action: Action) -> dict`, `dict_to_action(d: dict) -> Action`.

- [ ] **Step 1: Write failing tests**

```python
# tests/agent/test_action_space.py
import torch
from computer_agent.agent.action_space import (
    ActionType, Action, encode_action, decode_action, action_to_dict, dict_to_action
)

def test_action_types_complete():
    assert len(ActionType) == 7
    assert ActionType.CLICK in ActionType
    assert ActionType.POWERSHELL in ActionType

def test_click_action():
    a = Action(action_type=ActionType.CLICK, x=0.5, y=0.75, button="left")
    assert 0.0 <= a.x <= 1.0
    assert 0.0 <= a.y <= 1.0

def test_encode_decode_roundtrip():
    a = Action(action_type=ActionType.CLICK, x=0.5, y=0.75)
    encoded = encode_action(a)
    assert isinstance(encoded, torch.Tensor)
    decoded = decode_action(encoded, screen_w=1920, screen_h=1080)
    assert decoded.action_type == ActionType.CLICK
    assert abs(decoded.x - 0.5) < 0.01
    assert abs(decoded.y - 0.75) < 0.01

def test_normalized_coordinates():
    a = Action(action_type=ActionType.CLICK, x=0.5, y=0.5)
    decoded = decode_action(encode_action(a), screen_w=2560, screen_h=1440)
    assert decoded.action_type == ActionType.CLICK

def test_dict_roundtrip():
    a = Action(action_type=ActionType.POWERSHELL, powershell_command="Get-Process")
    d = action_to_dict(a)
    b = dict_to_action(d)
    assert b.action_type == ActionType.POWERSHELL
    assert b.powershell_command == "Get-Process"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/agent/test_action_space.py -v`
Expected: FAIL with ModuleNotFoundError

- [ ] **Step 3: Implement `action_space.py`**

`ActionType` is an `IntEnum` so values double as tensor indices. `encode_action` packs action_type as a one-hot (7 dims), coordinates as 2 floats, and uses a fixed-size encoding (total ~16 floats). `decode_action` reverses this, denormalizing coordinates to the given screen dimensions only for the returned Action's x/y fields (internally still 0-1). `action_to_dict` / `dict_to_action` use pydantic's `.model_dump()` / `.model_validate()` with the enum serialized by name.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/agent/test_action_space.py -v`
Expected: all 5 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: action space with 7 action types and normalized coordinates"
```

---

### Task 3: Desktop Environment — Screen Capture

**Files:**
- Create: `computer_agent/environment/__init__.py`
- Create: `computer_agent/environment/desktop.py`
- Create: `tests/environment/__init__.py`
- Create: `tests/environment/test_desktop.py`

**Interfaces:**
- Consumes: `AgentConfig` from Task 1
- Produces: `DesktopEnv` class with methods: `capture_screenshot() -> PIL.Image.Image`, `get_screen_resolution() -> tuple[int, int]`, `move_mouse(x: float, y: float) -> None` (normalized coords), `click(x: float, y: float, button: str = "left") -> None`, `double_click(x: float, y: float) -> None`, `type_text(text: str) -> None`, `press_key(key_combo: str) -> None`, `scroll(x: float, y: float, direction: str = "down", amount: int = 3) -> None`, `denormalize(x: float, y: float) -> tuple[int, int]`.

- [ ] **Step 1: Write failing tests**

```python
# tests/environment/test_desktop.py
from unittest.mock import patch, MagicMock
from PIL import Image
from computer_agent.environment.desktop import DesktopEnv
from computer_agent.config import AgentConfig

def test_screen_resolution():
    env = DesktopEnv(AgentConfig())
    w, h = env.get_screen_resolution()
    assert w > 0 and h > 0

def test_capture_screenshot():
    env = DesktopEnv(AgentConfig())
    img = env.capture_screenshot()
    assert isinstance(img, Image.Image)
    assert img.size[0] > 0 and img.size[1] > 0

def test_denormalize():
    env = DesktopEnv(AgentConfig())
    w, h = env.get_screen_resolution()
    px, py = env.denormalize(0.5, 0.5)
    assert px == w // 2
    assert py == h // 2

def test_denormalize_clamps():
    env = DesktopEnv(AgentConfig())
    w, h = env.get_screen_resolution()
    px, py = env.denormalize(1.5, -0.5)
    assert 0 <= px <= w
    assert 0 <= py <= h

@patch("computer_agent.environment.desktop.pyautogui")
def test_click_calls_pyautogui(mock_pag):
    env = DesktopEnv(AgentConfig())
    env.click(0.5, 0.5)
    mock_pag.click.assert_called_once()

@patch("computer_agent.environment.desktop.pyautogui")
def test_type_text(mock_pag):
    env = DesktopEnv(AgentConfig())
    env.type_text("hello")
    mock_pag.typewrite.assert_called_once_with("hello", interval=0.02)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/environment/test_desktop.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `desktop.py`**

`DesktopEnv.__init__` takes `AgentConfig`, gets screen resolution from `mss`, stores width/height. `capture_screenshot` uses `mss.mss()` to grab the primary monitor and converts to `PIL.Image.Image` (RGB). `denormalize` clamps inputs to [0,1] then multiplies by screen dimensions. All mouse/keyboard methods denormalize coordinates then delegate to `pyautogui` with `pyautogui.FAILSAFE = True`. `press_key` parses combo strings like `"ctrl+c"` into `pyautogui.hotkey("ctrl", "c")`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/environment/test_desktop.py -v`
Expected: all 6 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: desktop environment with screen capture and input simulation"
```

---

### Task 4: PowerShell Executor with Safety Gates

**Files:**
- Create: `computer_agent/environment/powershell.py`
- Create: `computer_agent/agent/safety.py`
- Create: `tests/environment/test_powershell.py`
- Create: `tests/agent/test_safety.py`

**Interfaces:**
- Consumes: `AgentConfig` from Task 1
- Produces: `SafetyClassifier` with `classify(command: str) -> SafetyLevel` where `SafetyLevel` is an enum (`SAFE`, `DESTRUCTIVE`, `UNKNOWN`). `PowerShellExecutor` with `execute(command: str, require_confirmation: bool = True) -> PowerShellResult` where `PowerShellResult` has `stdout: str`, `stderr: str`, `return_code: int`, `timed_out: bool`, `was_confirmed: bool`. The executor calls `SafetyClassifier` internally; if destructive and `require_confirmation=True`, it prompts via stdin before executing.

- [ ] **Step 1: Write failing tests for SafetyClassifier**

```python
# tests/agent/test_safety.py
from computer_agent.agent.safety import SafetyClassifier, SafetyLevel

def test_safe_commands():
    sc = SafetyClassifier()
    assert sc.classify("Get-Process") == SafetyLevel.SAFE
    assert sc.classify("Test-Path C:\\temp") == SafetyLevel.SAFE
    assert sc.classify("Get-ChildItem") == SafetyLevel.SAFE
    assert sc.classify("Measure-Object") == SafetyLevel.SAFE
    assert sc.classify("Select-Object Name") == SafetyLevel.SAFE

def test_destructive_commands():
    sc = SafetyClassifier()
    assert sc.classify("Remove-Item C:\\important") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Stop-Service sshd") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Set-ExecutionPolicy Unrestricted") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Restart-Computer") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("Clear-Content file.txt") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("rm -rf /") == SafetyLevel.DESTRUCTIVE
    assert sc.classify("del C:\\Windows\\*") == SafetyLevel.DESTRUCTIVE

def test_force_flag_always_destructive():
    sc = SafetyClassifier()
    assert sc.classify("New-Item -Force test.txt") == SafetyLevel.DESTRUCTIVE

def test_registry_always_destructive():
    sc = SafetyClassifier()
    assert sc.classify("Set-ItemProperty -Path HKLM:\\SOFTWARE") == SafetyLevel.DESTRUCTIVE

def test_unknown_commands():
    sc = SafetyClassifier()
    assert sc.classify("some-unknown-binary --delete-all") == SafetyLevel.UNKNOWN

def test_empty_command():
    sc = SafetyClassifier()
    assert sc.classify("") == SafetyLevel.SAFE
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/agent/test_safety.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `SafetyClassifier` in `agent/safety.py`**

Rule-based classifier. `SAFE_PREFIXES`: `Get-`, `Test-`, `Measure-`, `Select-`, `Format-`, `ConvertTo-`, `ConvertFrom-`, `Out-`, `Write-Output`, `Write-Host`, `Where-Object`, `Sort-Object`, `Group-Object`. `DESTRUCTIVE_PREFIXES`: `Remove-`, `Stop-`, `Set-`, `New-`, `Restart-`, `Clear-`, `Uninstall-`, `Disable-`, `Enable-`, `Rename-`, `Move-`. `DESTRUCTIVE_PATTERNS`: regex for `-Force`, `HKLM:`, `HKCU:`, `rm `, `del `, `rmdir`, `format `, `shutdown`, `Restart-Computer`. Parse the first token of the command, match against prefixes; then scan full command for patterns. Unknown verbs → `UNKNOWN`. Empty → `SAFE`. `UNKNOWN` is treated as confirm-required (fail-closed).

- [ ] **Step 4: Run safety tests to verify they pass**

Run: `python -m pytest tests/agent/test_safety.py -v`
Expected: all 6 PASS

- [ ] **Step 5: Write failing tests for PowerShellExecutor**

```python
# tests/environment/test_powershell.py
from computer_agent.environment.powershell import PowerShellExecutor, PowerShellResult
from computer_agent.config import AgentConfig

def test_execute_safe_command():
    ps = PowerShellExecutor(AgentConfig())
    result = ps.execute("Write-Output 'hello'")
    assert result.return_code == 0
    assert "hello" in result.stdout
    assert result.timed_out is False

def test_execute_returns_stderr():
    ps = PowerShellExecutor(AgentConfig())
    result = ps.execute("Write-Error 'oops' 2>&1")
    assert result.return_code != 0 or "oops" in result.stderr or "oops" in result.stdout

def test_timeout():
    cfg = AgentConfig(powershell_timeout=1)
    ps = PowerShellExecutor(cfg)
    result = ps.execute("Start-Sleep -Seconds 10")
    assert result.timed_out is True

def test_destructive_without_confirmation_blocked():
    cfg = AgentConfig(safety_confirm_destructive=True)
    ps = PowerShellExecutor(cfg)
    result = ps.execute("Remove-Item C:\\nonexistent", require_confirmation=True)
    assert result.was_confirmed is False
    assert result.return_code == -1
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `python -m pytest tests/environment/test_powershell.py -v`
Expected: FAIL

- [ ] **Step 7: Implement `PowerShellExecutor` in `environment/powershell.py`**

Uses `subprocess.run` with `["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]`, `capture_output=True`, `text=True`, `timeout=config.powershell_timeout`. Catches `subprocess.TimeoutExpired` → sets `timed_out=True`, kills the process. Internally creates a `SafetyClassifier`, checks the command before execution. If `DESTRUCTIVE` or `UNKNOWN` and `require_confirmation=True`, prompts via a confirmation callback (defaults to `input()` but injectable for testing). If not confirmed, returns `PowerShellResult(stdout="", stderr="Command blocked: confirmation denied", return_code=-1, timed_out=False, was_confirmed=False)`. The last test injects a callback that returns `False`.

- [ ] **Step 8: Run all tests to verify they pass**

Run: `python -m pytest tests/environment/test_powershell.py tests/agent/test_safety.py -v`
Expected: all PASS

- [ ] **Step 9: Commit**

```bash
git add -A && git commit -m "feat: PowerShell executor with safety classifier and destructive command gates"
```

---

### Task 5: Observation Builder

**Files:**
- Create: `computer_agent/environment/observation.py`
- Create: `tests/environment/test_observation.py`

**Interfaces:**
- Consumes: `DesktopEnv.capture_screenshot()` from Task 3, `Action` from Task 2
- Produces: `Observation` dataclass with `screenshot: torch.Tensor` (C,H,W normalized float32), `task_description: str`, `action_history: list[Action]`, `step_number: int`, `timestamp: float`. Function `build_observation(desktop: DesktopEnv, task: str, history: list[Action], step: int) -> Observation`. Function `preprocess_screenshot(img: PIL.Image.Image, target_size: tuple[int, int] = (224, 224)) -> torch.Tensor`.

- [ ] **Step 1: Write failing tests**

```python
# tests/environment/test_observation.py
import torch
from PIL import Image
from computer_agent.environment.observation import (
    Observation, build_observation, preprocess_screenshot
)

def test_preprocess_screenshot():
    img = Image.new("RGB", (1920, 1080), color=(128, 64, 32))
    tensor = preprocess_screenshot(img)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0

def test_preprocess_preserves_aspect_with_padding():
    img = Image.new("RGB", (2560, 1440), color=(255, 0, 0))
    tensor = preprocess_screenshot(img, target_size=(224, 224))
    assert tensor.shape == (3, 224, 224)

def test_observation_fields():
    obs = Observation(
        screenshot=torch.zeros(3, 224, 224),
        task_description="open notepad",
        action_history=[],
        step_number=0,
        timestamp=0.0,
    )
    assert obs.task_description == "open notepad"
    assert obs.step_number == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/environment/test_observation.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `observation.py`**

`preprocess_screenshot` resizes with aspect-ratio-preserving resize (fit within target, pad with black) using `torchvision.transforms`, converts to float32 tensor in [0,1]. `Observation` is a `@dataclass`. `build_observation` takes the DesktopEnv, calls `capture_screenshot()`, preprocesses it, and assembles the `Observation` with `time.time()` as timestamp.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/environment/test_observation.py -v`
Expected: all 3 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: observation builder with screenshot preprocessing"
```

---

### Task 6: Vision-Action Transformer Model

**Files:**
- Create: `computer_agent/agent/model.py`
- Create: `tests/agent/test_model.py`

**Interfaces:**
- Consumes: `Observation` from Task 5, `ActionType` enum and `encode_action`/`decode_action` from Task 2
- Produces: `VisionActionTransformer(nn.Module)` with `forward(screenshot: Tensor, task_tokens: Tensor, action_history_tokens: Tensor) -> dict[str, Tensor]` returning `{"action_type_logits": (B, 7), "click_coords": (B, 2), "text_logits": (B, seq_len, vocab_size), "key_logits": (B, num_keys), "scroll_logits": (B, 4), "ps_logits": (B, seq_len, vocab_size)}`. Also `predict(observation: Observation) -> Action` which runs forward, samples from heads, and returns a decoded Action. `Tokenizer` class with `encode(text: str) -> Tensor` and `decode(tensor: Tensor) -> str` using a character-level vocabulary.

- [ ] **Step 1: Write failing tests**

```python
# tests/agent/test_model.py
import torch
from computer_agent.agent.model import VisionActionTransformer, Tokenizer

def test_model_forward_shape():
    model = VisionActionTransformer()
    batch = 2
    screenshot = torch.randn(batch, 3, 224, 224)
    task_tokens = torch.randint(0, 128, (batch, 32))
    history_tokens = torch.randint(0, 128, (batch, 64))
    out = model(screenshot, task_tokens, history_tokens)
    assert out["action_type_logits"].shape == (batch, 7)
    assert out["click_coords"].shape == (batch, 2)
    assert out["click_coords"].min() >= 0.0
    assert out["click_coords"].max() <= 1.0

def test_model_param_count():
    model = VisionActionTransformer()
    total = sum(p.numel() for p in model.parameters())
    assert 50_000_000 < total < 300_000_000  # 50M-300M range

def test_model_predict():
    from computer_agent.environment.observation import Observation
    from computer_agent.agent.action_space import Action
    model = VisionActionTransformer()
    obs = Observation(
        screenshot=torch.randn(3, 224, 224),
        task_description="open notepad",
        action_history=[],
        step_number=0,
        timestamp=0.0,
    )
    action = model.predict(obs)
    assert isinstance(action, Action)

def test_tokenizer_roundtrip():
    tok = Tokenizer()
    text = "Get-Process | Select-Object Name"
    tokens = tok.encode(text)
    decoded = tok.decode(tokens)
    assert decoded == text

def test_tokenizer_handles_unknown():
    tok = Tokenizer()
    tokens = tok.encode("🎉")
    decoded = tok.decode(tokens)
    assert isinstance(decoded, str)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/agent/test_model.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `VisionActionTransformer` in `agent/model.py`**

**Vision encoder:** `torchvision.models.efficientnet_b0(weights=None)` with the classifier head removed, outputting a 1280-dim feature vector (global average pool). **Context encoder:** `nn.TransformerEncoder` with 4 layers, d_model=512, nhead=8, dim_feedforward=1024. Takes concatenated task_tokens and history_tokens through an `nn.Embedding(vocab_size=256, d_model=512)` → positional encoding → transformer. **Fusion:** project vision features to 512 dims, concatenate with context encoder output's CLS token, pass through 2-layer MLP (512→512). **Action heads:** `action_type_head`: Linear(512, 7). `click_head`: Linear(512, 2) → sigmoid (normalized coords). `text_head`: Linear(512, seq_len * vocab_size) reshaped. `key_head`: Linear(512, 64) for 64 common key combos. `scroll_head`: Linear(512, 4) for 4 directions. `ps_head`: shares architecture with text_head. **Tokenizer:** character-level, vocab = printable ASCII + special tokens (PAD=0, UNK=1, BOS=2, EOS=3), vocab_size=256. `predict` runs forward in `torch.no_grad()`, takes argmax on action_type_logits, then reads the corresponding head's output.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/agent/test_model.py -v`
Expected: all 5 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: VisionActionTransformer with ~150M params and character-level tokenizer"
```

---

### Task 7: Agent Loop and Kill Switch

**Files:**
- Create: `computer_agent/agent/loop.py`
- Create: `tests/agent/test_loop.py`

**Interfaces:**
- Consumes: `VisionActionTransformer.predict()` from Task 6, `DesktopEnv` from Task 3, `PowerShellExecutor` from Task 4, `build_observation` from Task 5, `Action`/`ActionType` from Task 2, `AgentConfig` from Task 1
- Produces: `AgentLoop` class with `run(task: str) -> list[Action]` that loops: observe → predict → execute → repeat, until model outputs `WAIT` with no prior action change for 3 consecutive steps or `max_steps_per_task` is reached. `register_kill_switch(hotkey: str = "ctrl+shift+q") -> None` to register a global hotkey that stops the loop immediately. `StepResult` dataclass with `observation: Observation`, `action: Action`, `executed: bool`, `step: int`.

- [ ] **Step 1: Write failing tests**

```python
# tests/agent/test_loop.py
from unittest.mock import MagicMock, patch
import torch
from computer_agent.agent.loop import AgentLoop, StepResult
from computer_agent.agent.action_space import Action, ActionType
from computer_agent.config import AgentConfig

def test_loop_stops_at_max_steps():
    cfg = AgentConfig(max_steps_per_task=5)
    loop = AgentLoop(cfg)
    # Mock everything to always return WAIT action
    loop.model = MagicMock()
    loop.model.predict.return_value = Action(action_type=ActionType.WAIT)
    loop.desktop = MagicMock()
    loop.desktop.capture_screenshot.return_value = MagicMock()
    loop.desktop.get_screen_resolution.return_value = (1920, 1080)
    results = loop.run("test task")
    assert len(results) <= 5

def test_loop_returns_step_results():
    cfg = AgentConfig(max_steps_per_task=1)
    loop = AgentLoop(cfg)
    loop.model = MagicMock()
    loop.model.predict.return_value = Action(action_type=ActionType.WAIT)
    loop.desktop = MagicMock()
    loop.desktop.capture_screenshot.return_value = MagicMock()
    loop.desktop.get_screen_resolution.return_value = (1920, 1080)
    results = loop.run("test task")
    assert len(results) == 1
    assert isinstance(results[0], StepResult)

def test_kill_switch_flag():
    cfg = AgentConfig(max_steps_per_task=100)
    loop = AgentLoop(cfg)
    loop._killed = True
    loop.model = MagicMock()
    loop.model.predict.return_value = Action(action_type=ActionType.CLICK, x=0.5, y=0.5)
    loop.desktop = MagicMock()
    loop.desktop.capture_screenshot.return_value = MagicMock()
    loop.desktop.get_screen_resolution.return_value = (1920, 1080)
    results = loop.run("test task")
    assert len(results) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/agent/test_loop.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `AgentLoop` in `agent/loop.py`**

`__init__` creates the `DesktopEnv`, `PowerShellExecutor`, and loads or creates a `VisionActionTransformer`. `run` loops: build_observation → model.predict → execute action (via desktop methods for mouse/keyboard, via PowerShellExecutor for POWERSHELL actions) → append StepResult. Checks `_killed` flag at top of each iteration. `register_kill_switch` uses `pynput.keyboard.GlobalHotKeys` to set `_killed = True` on the configured hotkey. For POWERSHELL actions, the executor handles safety confirmation. For 3 consecutive WAIT actions with no other action in between, the loop terminates early (task considered complete).

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/agent/test_loop.py -v`
Expected: all 3 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: agent loop with kill switch and step limit"
```

---

### Task 8: Demonstration Recorder

**Files:**
- Create: `computer_agent/training/__init__.py`
- Create: `computer_agent/training/recorder.py`
- Create: `tests/training/__init__.py`
- Create: `tests/training/test_recorder.py`

**Interfaces:**
- Consumes: `DesktopEnv.capture_screenshot()` from Task 3, `Action`/`ActionType`/`action_to_dict` from Task 2
- Produces: `DemonstrationRecorder` with `start_recording(task: str, save_dir: Path) -> None`, `stop_recording() -> Path` (returns path to saved demo file), `record_action(action: Action) -> None`. Saves demonstrations as a directory containing `metadata.json` (task description, timestamp, screen resolution, number of steps) and numbered frame files: `frame_NNNN.png` (screenshot) + `frame_NNNN.json` (action as dict). Also `load_demonstration(demo_dir: Path) -> list[tuple[PIL.Image.Image, Action]]`.

- [ ] **Step 1: Write failing tests**

```python
# tests/training/test_recorder.py
import tempfile
from pathlib import Path
from PIL import Image
from unittest.mock import MagicMock
from computer_agent.training.recorder import DemonstrationRecorder, load_demonstration
from computer_agent.agent.action_space import Action, ActionType

def test_record_and_load(tmp_path):
    recorder = DemonstrationRecorder()
    recorder.desktop = MagicMock()
    recorder.desktop.capture_screenshot.return_value = Image.new("RGB", (1920, 1080))
    recorder.desktop.get_screen_resolution.return_value = (1920, 1080)
    recorder.start_recording("test task", tmp_path / "demo1")
    recorder.record_action(Action(action_type=ActionType.CLICK, x=0.5, y=0.5))
    recorder.record_action(Action(action_type=ActionType.TYPE, text="hello"))
    demo_path = recorder.stop_recording()
    assert demo_path.exists()
    assert (demo_path / "metadata.json").exists()
    frames = load_demonstration(demo_path)
    assert len(frames) == 2
    assert isinstance(frames[0][0], Image.Image)
    assert isinstance(frames[0][1], Action)
    assert frames[1][1].text == "hello"

def test_metadata_saved(tmp_path):
    import json
    recorder = DemonstrationRecorder()
    recorder.desktop = MagicMock()
    recorder.desktop.capture_screenshot.return_value = Image.new("RGB", (100, 100))
    recorder.desktop.get_screen_resolution.return_value = (100, 100)
    recorder.start_recording("open calc", tmp_path / "demo2")
    recorder.record_action(Action(action_type=ActionType.WAIT))
    recorder.stop_recording()
    meta = json.loads((tmp_path / "demo2" / "metadata.json").read_text())
    assert meta["task"] == "open calc"
    assert meta["num_steps"] == 1
    assert "screen_resolution" in meta
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/training/test_recorder.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `recorder.py`**

`start_recording` creates the save directory, stores task and start time. `record_action` captures a screenshot via `self.desktop`, saves it as `frame_NNNN.png`, saves the action dict as `frame_NNNN.json`, increments frame counter. `stop_recording` writes `metadata.json` and resets state. `load_demonstration` reads the metadata, iterates frame files in order, loads each PNG and JSON, returns list of `(Image, Action)` tuples.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/training/test_recorder.py -v`
Expected: all 2 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: demonstration recorder for collecting training data"
```

---

### Task 9: Training Dataset and Supervised Trainer

**Files:**
- Create: `computer_agent/training/dataset.py`
- Create: `computer_agent/training/trainer.py`
- Create: `tests/training/test_dataset.py`
- Create: `tests/training/test_trainer.py`

**Interfaces:**
- Consumes: `load_demonstration` from Task 8, `preprocess_screenshot` from Task 5, `encode_action` from Task 2, `VisionActionTransformer` from Task 6, `Tokenizer` from Task 6, `AgentConfig` from Task 1
- Produces: `DemonstrationDataset(torch.utils.data.Dataset)` with `__len__` and `__getitem__` returning `(screenshot_tensor, task_tokens, history_tokens, action_target)`. `SupervisedTrainer` with `train(model: VisionActionTransformer, dataset: DemonstrationDataset, epochs: int, lr: float, save_dir: Path) -> dict[str, list[float]]` returning loss curves. Uses cross-entropy for action type, MSE for coordinates, cross-entropy for text/PS tokens. Logs to TensorBoard.

- [ ] **Step 1: Write failing tests for dataset**

```python
# tests/training/test_dataset.py
import torch
import tempfile
from pathlib import Path
from PIL import Image
import json
from computer_agent.training.dataset import DemonstrationDataset

def test_dataset_length(tmp_path):
    # Create a minimal demo
    demo_dir = tmp_path / "demo1"
    demo_dir.mkdir()
    Image.new("RGB", (224, 224)).save(demo_dir / "frame_0000.png")
    (demo_dir / "frame_0000.json").write_text(json.dumps({
        "action_type": "CLICK", "x": 0.5, "y": 0.5,
        "button": "left", "text": "", "key_combo": "",
        "scroll_direction": "down", "scroll_amount": 3,
        "powershell_command": ""
    }))
    (demo_dir / "metadata.json").write_text(json.dumps({
        "task": "test", "num_steps": 1,
        "screen_resolution": [224, 224], "timestamp": 0.0
    }))
    ds = DemonstrationDataset([demo_dir])
    assert len(ds) == 1

def test_dataset_getitem_shapes(tmp_path):
    demo_dir = tmp_path / "demo1"
    demo_dir.mkdir()
    Image.new("RGB", (224, 224)).save(demo_dir / "frame_0000.png")
    (demo_dir / "frame_0000.json").write_text(json.dumps({
        "action_type": "CLICK", "x": 0.5, "y": 0.5,
        "button": "left", "text": "", "key_combo": "",
        "scroll_direction": "down", "scroll_amount": 3,
        "powershell_command": ""
    }))
    (demo_dir / "metadata.json").write_text(json.dumps({
        "task": "test", "num_steps": 1,
        "screen_resolution": [224, 224], "timestamp": 0.0
    }))
    ds = DemonstrationDataset([demo_dir])
    screenshot, task_tok, hist_tok, target = ds[0]
    assert screenshot.shape == (3, 224, 224)
    assert isinstance(task_tok, torch.Tensor)
    assert isinstance(target, torch.Tensor)
```

- [ ] **Step 2: Write failing tests for trainer**

```python
# tests/training/test_trainer.py
import torch
from computer_agent.training.trainer import SupervisedTrainer
from computer_agent.agent.model import VisionActionTransformer
from computer_agent.training.dataset import DemonstrationDataset
from unittest.mock import MagicMock

def test_trainer_one_epoch(tmp_path):
    model = VisionActionTransformer()
    # Create a mock dataset with 4 samples
    ds = MagicMock(spec=DemonstrationDataset)
    ds.__len__ = MagicMock(return_value=4)
    ds.__getitem__ = MagicMock(return_value=(
        torch.randn(3, 224, 224),
        torch.randint(0, 128, (32,)),
        torch.randint(0, 128, (64,)),
        torch.tensor([0, 0.5, 0.5]),  # action_type=0, coords
    ))
    trainer = SupervisedTrainer(device="cpu")
    losses = trainer.train(model, ds, epochs=1, lr=1e-4, save_dir=tmp_path)
    assert "total_loss" in losses
    assert len(losses["total_loss"]) > 0
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `python -m pytest tests/training/test_dataset.py tests/training/test_trainer.py -v`
Expected: FAIL

- [ ] **Step 4: Implement `dataset.py`**

`DemonstrationDataset.__init__` takes `list[Path]` of demo directories, reads all metadata files, indexes all frames across all demos. `__getitem__` loads the PNG, preprocesses it, tokenizes the task description from metadata, encodes the action history (previous actions in this demo up to this frame, capped at 16), and returns the target action encoded as a tensor.

- [ ] **Step 5: Implement `trainer.py`**

`SupervisedTrainer.train` creates a `DataLoader` (batch_size=16, shuffle=True), `Adam` optimizer, and runs the training loop. Loss: `CrossEntropyLoss` on action_type_logits vs target action type + `MSELoss` on click_coords vs target coords (weighted 0.5, only when action type is CLICK) + `CrossEntropyLoss` on text_logits vs target text tokens (only for TYPE/POWERSHELL actions). Logs per-epoch total loss and per-head losses to TensorBoard under `save_dir/runs/`. Saves checkpoint every epoch to `save_dir/checkpoints/epoch_N.pth`.

- [ ] **Step 6: Run tests to verify they pass**

Run: `python -m pytest tests/training/test_dataset.py tests/training/test_trainer.py -v`
Expected: all PASS

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat: demonstration dataset and supervised trainer with TensorBoard logging"
```

---

### Task 10: Free API Fallback Planner

**Files:**
- Create: `computer_agent/api_fallback/__init__.py`
- Create: `computer_agent/api_fallback/planner_api.py`
- Create: `tests/api_fallback/__init__.py`
- Create: `tests/api_fallback/test_planner_api.py`

**Interfaces:**
- Consumes: `AgentConfig` from Task 1 (API keys)
- Produces: `PlannerAPI` with `plan_task(task: str, context: str = "") -> list[str]` that returns a list of step descriptions. `get_powershell_command(task: str, context: str = "") -> str` that returns a PowerShell command for a described task. Both try Gemini first, fall back to Groq, fall back to returning an empty list / empty string with a warning. `APIProvider` enum (`GEMINI`, `GROQ`, `NONE`).

- [ ] **Step 1: Write failing tests**

```python
# tests/api_fallback/test_planner_api.py
from unittest.mock import patch, MagicMock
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/api_fallback/test_planner_api.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `planner_api.py`**

`PlannerAPI.__init__` stores config and sets up API clients (lazy — only imported/initialized if key is present). `_call_gemini` uses `google.generativeai` with `gemini-2.0-flash` model, system prompt "You are a task planner for a computer agent. Break tasks into concrete steps. Respond with one step per line, no numbering." `_call_groq` uses `groq.Groq` with `llama-3.3-70b-versatile`. Both methods have try/except that returns `None` on failure. `plan_task` tries Gemini → Groq → empty list. `get_powershell_command` sends a prompt asking for a single PowerShell command with no explanation.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/api_fallback/test_planner_api.py -v`
Expected: all 4 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: free API fallback planner with Gemini and Groq support"
```

---

### Task 11: Main Entry Point and CLI

**Files:**
- Create: `computer_agent/main.py`
- Create: `tests/test_main.py`

**Interfaces:**
- Consumes: `AgentLoop` from Task 7, `DemonstrationRecorder` from Task 8, `SupervisedTrainer`/`DemonstrationDataset` from Task 9, `AgentConfig` from Task 1, `PlannerAPI` from Task 10
- Produces: CLI with subcommands: `run <task>` (run agent on a task), `record <task>` (record a demonstration), `train <data_dir>` (train on collected demos), `eval <task>` (run a scripted benchmark), `status` (show hardware, model, config info). Uses `argparse`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_main.py
from unittest.mock import patch, MagicMock
from computer_agent.main import build_parser, handle_status

def test_parser_subcommands():
    parser = build_parser()
    args = parser.parse_args(["status"])
    assert args.command == "status"

def test_parser_run():
    parser = build_parser()
    args = parser.parse_args(["run", "open notepad"])
    assert args.command == "run"
    assert args.task == "open notepad"

def test_parser_record():
    parser = build_parser()
    args = parser.parse_args(["record", "file management demo"])
    assert args.command == "record"
    assert args.task == "file management demo"

def test_parser_train():
    parser = build_parser()
    args = parser.parse_args(["train", "data/demos"])
    assert args.command == "train"
    assert args.data_dir == "data/demos"

def test_status_runs():
    with patch("computer_agent.main.detect_hardware", return_value={
        "cpu_count": 8, "ram_gb": 16.0, "gpu_available": False,
        "screen_resolution": (1920, 1080)
    }):
        handle_status()  # Should not raise
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_main.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `main.py`**

`build_parser` creates an `argparse.ArgumentParser` with subparsers for each command. `handle_run` creates `AgentConfig`, `AgentLoop`, registers the kill switch, and calls `loop.run(task)`. `handle_record` creates a `DemonstrationRecorder`, starts recording, listens for keyboard/mouse events via `pynput`, and saves on Ctrl+C. `handle_train` globs demo directories from `data_dir`, creates `DemonstrationDataset` and `SupervisedTrainer`, runs training. `handle_status` prints hardware info, model param count if loaded, config summary. `main()` dispatches based on `args.command`. Entry point: `if __name__ == "__main__": main()`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_main.py -v`
Expected: all 5 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: CLI entry point with run, record, train, eval, and status commands"
```

---

### Task 12: Evaluation Harness

**Files:**
- Create: `computer_agent/evaluation/__init__.py`
- Create: `computer_agent/evaluation/benchmarks.py`
- Create: `computer_agent/evaluation/metrics.py`
- Create: `tests/evaluation/__init__.py`
- Create: `tests/evaluation/test_metrics.py`

**Interfaces:**
- Consumes: `AgentLoop` from Task 7, `StepResult` from Task 7, `PowerShellExecutor` from Task 4
- Produces: `Benchmark` dataclass with `name: str`, `task: str`, `verification_command: str` (PowerShell command to check if task succeeded), `expected_output_contains: str`, `max_steps: int = 50`. `BenchmarkSuite` with `run_all(agent_loop: AgentLoop) -> BenchmarkReport`. `BenchmarkReport` with `results: list[BenchmarkResult]`, `success_rate: float`, `avg_steps: float`, `avg_time: float`. `compute_metrics(step_results: list[StepResult]) -> dict[str, float]` returning `action_count`, `unique_action_types`, `avg_step_time`, `powershell_commands_run`, `destructive_commands_blocked`.

- [ ] **Step 1: Write failing tests**

```python
# tests/evaluation/test_metrics.py
from computer_agent.evaluation.metrics import compute_metrics
from computer_agent.evaluation.benchmarks import Benchmark, BUILTIN_BENCHMARKS
from computer_agent.agent.loop import StepResult
from computer_agent.agent.action_space import Action, ActionType
from computer_agent.environment.observation import Observation
import torch

def test_compute_metrics():
    results = [
        StepResult(
            observation=Observation(torch.zeros(3,224,224), "test", [], 0, 0.0),
            action=Action(action_type=ActionType.CLICK, x=0.5, y=0.5),
            executed=True, step=0
        ),
        StepResult(
            observation=Observation(torch.zeros(3,224,224), "test", [], 1, 1.0),
            action=Action(action_type=ActionType.POWERSHELL, powershell_command="Get-Date"),
            executed=True, step=1
        ),
    ]
    m = compute_metrics(results)
    assert m["action_count"] == 2
    assert m["powershell_commands_run"] == 1
    assert m["unique_action_types"] == 2

def test_builtin_benchmarks_exist():
    assert len(BUILTIN_BENCHMARKS) >= 3
    for b in BUILTIN_BENCHMARKS:
        assert isinstance(b, Benchmark)
        assert b.name
        assert b.task
        assert b.verification_command
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/evaluation/test_metrics.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `metrics.py` and `benchmarks.py`**

`compute_metrics` iterates StepResults and computes the counts. `Benchmark` is a frozen dataclass. `BUILTIN_BENCHMARKS` is a list of at least 5 benchmarks: "Create a folder named test_folder on Desktop" (verify: `Test-Path`), "List all running processes and save to a file" (verify: `Test-Path`), "Open Notepad" (verify: `Get-Process notepad`), "Get system IP address" (verify: check stdout contains IP pattern), "Find all .txt files in Documents" (verify: check stdout is non-empty). `BenchmarkSuite.run_all` runs each benchmark's task through the agent loop, then executes the verification command, checks if output contains expected string, records pass/fail + step count + time.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/evaluation/test_metrics.py -v`
Expected: all 2 PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: evaluation harness with built-in benchmarks and metrics"
```

---

### Task 13: Integration Test — Full Loop Smoke Test

**Files:**
- Create: `tests/test_integration.py`

**Interfaces:**
- Consumes: all prior tasks
- Produces: one integration test that proves the full pipeline works end-to-end with mocked I/O

- [ ] **Step 1: Write integration test**

```python
# tests/test_integration.py
import torch
from unittest.mock import MagicMock, patch
from PIL import Image
from computer_agent.config import AgentConfig
from computer_agent.agent.loop import AgentLoop
from computer_agent.agent.action_space import Action, ActionType
from computer_agent.agent.model import VisionActionTransformer
from computer_agent.training.recorder import DemonstrationRecorder
from computer_agent.training.dataset import DemonstrationDataset
from computer_agent.evaluation.metrics import compute_metrics

def test_full_loop_with_mocked_desktop():
    """Smoke test: agent loop runs, records, builds dataset, computes metrics."""
    cfg = AgentConfig(max_steps_per_task=3)
    loop = AgentLoop(cfg)

    # Mock desktop to return a black screen
    loop.desktop = MagicMock()
    loop.desktop.capture_screenshot.return_value = Image.new("RGB", (1920, 1080))
    loop.desktop.get_screen_resolution.return_value = (1920, 1080)

    # Run with untrained model (random actions)
    results = loop.run("test task")
    assert len(results) <= 3
    assert all(isinstance(r.action, Action) for r in results)

    # Compute metrics
    metrics = compute_metrics(results)
    assert metrics["action_count"] == len(results)

def test_model_save_and_load(tmp_path):
    model = VisionActionTransformer()
    path = tmp_path / "model.pth"
    torch.save(model.state_dict(), path)
    model2 = VisionActionTransformer()
    model2.load_state_dict(torch.load(path, weights_only=True))
    # Verify same output
    x = torch.randn(1, 3, 224, 224)
    t = torch.randint(0, 128, (1, 32))
    h = torch.randint(0, 128, (1, 64))
    out1 = model(x, t, h)
    out2 = model2(x, t, h)
    assert torch.allclose(out1["action_type_logits"], out2["action_type_logits"])
```

- [ ] **Step 2: Run integration tests**

Run: `python -m pytest tests/test_integration.py -v`
Expected: all 2 PASS

- [ ] **Step 3: Run full test suite**

Run: `python -m pytest tests/ -v --tb=short`
Expected: all tests PASS

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "test: integration smoke test for full agent pipeline"
```
