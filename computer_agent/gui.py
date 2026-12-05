from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
from pathlib import Path
from PIL import Image, ImageTk

from computer_agent.config import AgentConfig, detect_hardware
from computer_agent.agent.action_space import Action, ActionType
from computer_agent.agent.model import VisionActionTransformer
from computer_agent.environment.desktop import DesktopEnv
from computer_agent.environment.observation import build_observation
from computer_agent.environment.powershell import PowerShellExecutor
from computer_agent.agent.safety import SafetyClassifier, SafetyLevel
from computer_agent.training.recorder import DemonstrationRecorder
from computer_agent.training.dataset import DemonstrationDataset
from computer_agent.training.trainer import SupervisedTrainer
from computer_agent.agent.nes_model import NESVisionModel
from computer_agent.environment.nes_env import NESButton, NESEnv, ExternalNESEnv, NUM_NES_ACTIONS, SIMPLE_ACTION_COUNT
from computer_agent.training.nes_data import NESEpisode, save_episode, record_random_episodes, NESDataset
from computer_agent.training.nes_trainer import NESRLTrainer
from computer_agent.self_play import SelfPlayLoop


class AgentGUI:
    PREVIEW_W = 480
    PREVIEW_H = 300

    def __init__(self) -> None:
        self.config = AgentConfig()
        self.desktop = DesktopEnv(self.config)
        self.ps_executor = PowerShellExecutor(
            self.config, confirm_callback=self._confirm_command
        )
        self.model = VisionActionTransformer()
        self.nes_model = NESVisionModel(use_curiosity=True)
        self.recorder: DemonstrationRecorder | None = None
        self._running = False
        self._recording = False
        self._killed = False
        self._step_count = 0
        self._nes_training = False
        self._nes_playing = False

        self.root = tk.Tk()
        self.root.title("Computer Agent")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        self.root.configure(bg="#1e1e2e")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#1e1e2e")
        style.configure("TLabel", background="#1e1e2e", foreground="#cdd6f4", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"), foreground="#89b4fa")
        style.configure("Status.TLabel", font=("Segoe UI", 9), foreground="#a6adc8")
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("Run.TButton", font=("Segoe UI", 10, "bold"))
        style.configure("Stop.TButton", font=("Segoe UI", 10, "bold"))
        style.configure("TNotebook", background="#1e1e2e")
        style.configure("TNotebook.Tab", font=("Segoe UI", 10), padding=[12, 4])
        style.configure("TEntry", font=("Segoe UI", 10))
        style.configure("TLabelframe", background="#1e1e2e", foreground="#cdd6f4")
        style.configure("TLabelframe.Label", background="#1e1e2e", foreground="#89b4fa", font=("Segoe UI", 10, "bold"))

        self._build_ui()
        self._update_preview()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Title bar
        title_frame = ttk.Frame(main)
        title_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(title_frame, text="Computer Agent", style="Title.TLabel").pack(side=tk.LEFT)
        self.status_label = ttk.Label(title_frame, text="Idle", style="Status.TLabel")
        self.status_label.pack(side=tk.RIGHT)

        # Notebook
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self._build_control_tab()
        self._build_record_tab()
        self._build_train_tab()
        self._build_nes_tab()
        self._build_settings_tab()

    # ── Control Tab ──────────────────────────────────────────────
    def _build_control_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  Control  ")

        top = ttk.Frame(tab)
        top.pack(fill=tk.X, padx=8, pady=8)

        ttk.Label(top, text="Task:").pack(side=tk.LEFT, padx=(0, 4))
        self.task_entry = ttk.Entry(top, width=50)
        self.task_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.task_entry.insert(0, "open notepad")

        self.run_btn = ttk.Button(top, text="▶ Run", style="Run.TButton", command=self._on_run)
        self.run_btn.pack(side=tk.LEFT, padx=2)
        self.stop_btn = ttk.Button(top, text="■ Stop", style="Stop.TButton", command=self._on_stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=2)

        content = ttk.Frame(tab)
        content.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # Preview
        preview_frame = ttk.LabelFrame(content, text="Screen Preview")
        preview_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 8))

        self.preview_canvas = tk.Canvas(
            preview_frame, width=self.PREVIEW_W, height=self.PREVIEW_H,
            bg="#181825", highlightthickness=0
        )
        self.preview_canvas.pack(padx=4, pady=4)
        self._preview_image = None

        # Step info under preview
        info_frame = ttk.Frame(preview_frame)
        info_frame.pack(fill=tk.X, padx=4, pady=(0, 4))
        self.step_label = ttk.Label(info_frame, text="Steps: 0", style="Status.TLabel")
        self.step_label.pack(side=tk.LEFT)
        self.action_label = ttk.Label(info_frame, text="Action: —", style="Status.TLabel")
        self.action_label.pack(side=tk.RIGHT)

        # Action log
        log_frame = ttk.LabelFrame(content, text="Action Log")
        log_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_frame, width=40, height=20,
            bg="#181825", fg="#cdd6f4", insertbackground="#cdd6f4",
            font=("Consolas", 9), state=tk.DISABLED, wrap=tk.WORD
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    # ── Record Tab ───────────────────────────────────────────────
    def _build_record_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  Record  ")

        frame = ttk.LabelFrame(tab, text="Demonstration Recorder")
        frame.pack(fill=tk.X, padx=12, pady=12)

        row1 = ttk.Frame(frame)
        row1.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row1, text="Task:").pack(side=tk.LEFT, padx=(0, 4))
        self.record_task_entry = ttk.Entry(row1, width=50)
        self.record_task_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.record_task_entry.insert(0, "demo task")

        row2 = ttk.Frame(frame)
        row2.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(row2, text="Save to:").pack(side=tk.LEFT, padx=(0, 4))
        self.record_dir_var = tk.StringVar(value=str(Path(__file__).resolve().parent.parent / "training_data"))
        ttk.Entry(row2, textvariable=self.record_dir_var, width=40).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(row2, text="Browse", command=self._browse_record_dir).pack(side=tk.LEFT)

        row3 = ttk.Frame(frame)
        row3.pack(fill=tk.X, padx=8, pady=(0, 8))
        self.record_btn = ttk.Button(row3, text="⏺ Start Recording", command=self._on_record_start)
        self.record_btn.pack(side=tk.LEFT, padx=2)
        self.record_stop_btn = ttk.Button(row3, text="⏹ Stop Recording", command=self._on_record_stop, state=tk.DISABLED)
        self.record_stop_btn.pack(side=tk.LEFT, padx=2)
        self.record_status = ttk.Label(row3, text="Not recording", style="Status.TLabel")
        self.record_status.pack(side=tk.LEFT, padx=8)

        self.record_count_label = ttk.Label(frame, text="Frames captured: 0", style="Status.TLabel")
        self.record_count_label.pack(padx=8, pady=(0, 8), anchor=tk.W)

    # ── Train Tab ────────────────────────────────────────────────
    def _build_train_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  Train  ")

        frame = ttk.LabelFrame(tab, text="Supervised Training")
        frame.pack(fill=tk.X, padx=12, pady=12)

        row1 = ttk.Frame(frame)
        row1.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row1, text="Data dir:").pack(side=tk.LEFT, padx=(0, 4))
        self.train_dir_var = tk.StringVar(value=str(Path(__file__).resolve().parent.parent / "training_data"))
        ttk.Entry(row1, textvariable=self.train_dir_var, width=40).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(row1, text="Browse", command=self._browse_train_dir).pack(side=tk.LEFT)

        row2 = ttk.Frame(frame)
        row2.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(row2, text="Epochs:").pack(side=tk.LEFT, padx=(0, 4))
        self.epochs_var = tk.IntVar(value=10)
        ttk.Spinbox(row2, from_=1, to=1000, textvariable=self.epochs_var, width=6).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(row2, text="Learning rate:").pack(side=tk.LEFT, padx=(0, 4))
        self.lr_var = tk.StringVar(value="0.0001")
        ttk.Entry(row2, textvariable=self.lr_var, width=10).pack(side=tk.LEFT)

        row3 = ttk.Frame(frame)
        row3.pack(fill=tk.X, padx=8, pady=(0, 8))
        self.train_btn = ttk.Button(row3, text="▶ Start Training", command=self._on_train)
        self.train_btn.pack(side=tk.LEFT, padx=2)
        self.train_status = ttk.Label(row3, text="Ready", style="Status.TLabel")
        self.train_status.pack(side=tk.LEFT, padx=8)

        self.train_progress = ttk.Progressbar(frame, mode="determinate", length=400)
        self.train_progress.pack(padx=8, pady=(0, 8), fill=tk.X)

        self.train_log = scrolledtext.ScrolledText(
            tab, width=60, height=12,
            bg="#181825", fg="#cdd6f4", insertbackground="#cdd6f4",
            font=("Consolas", 9), state=tk.DISABLED, wrap=tk.WORD
        )
        self.train_log.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

    # ── NES Tab ───────────────────────────────────────────────────
    def _build_nes_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  NES Games  ")

        # Game selection
        sel_frame = ttk.LabelFrame(tab, text="Game Setup")
        sel_frame.pack(fill=tk.X, padx=12, pady=12)

        row1 = ttk.Frame(sel_frame)
        row1.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row1, text="ROM file:").pack(side=tk.LEFT, padx=(0, 4))
        self.nes_rom_var = tk.StringVar()
        ttk.Entry(row1, textvariable=self.nes_rom_var, width=40).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(row1, text="Browse", command=self._browse_nes_rom).pack(side=tk.LEFT)

        row1a = ttk.Frame(sel_frame)
        row1a.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(row1a, text="Emulator:").pack(side=tk.LEFT, padx=(0, 4))
        self.nes_emu_var = tk.StringVar()
        ttk.Entry(row1a, textvariable=self.nes_emu_var, width=40).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(row1a, text="Browse", command=self._browse_nes_emu).pack(side=tk.LEFT)
        self.nes_emu_hint = ttk.Label(row1a, text="(for unsupported mappers)", style="Status.TLabel")
        self.nes_emu_hint.pack(side=tk.LEFT, padx=(4, 0))

        row1b = ttk.Frame(sel_frame)
        row1b.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(row1b, text="Built-in game:").pack(side=tk.LEFT, padx=(0, 4))
        self.nes_game_var = tk.StringVar()
        self.nes_game_combo = ttk.Combobox(row1b, textvariable=self.nes_game_var, width=35, state="readonly")
        self.nes_game_combo.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(row1b, text="Refresh Games", command=self._refresh_nes_games).pack(side=tk.LEFT)

        # Play / Watch section
        play_frame = ttk.LabelFrame(tab, text="Watch AI Play")
        play_frame.pack(fill=tk.X, padx=12, pady=(0, 12))

        play_row = ttk.Frame(play_frame)
        play_row.pack(fill=tk.X, padx=8, pady=8)
        self.nes_watch_btn = ttk.Button(play_row, text="Watch AI Play", command=self._nes_watch_play)
        self.nes_watch_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.nes_selfplay_btn = ttk.Button(play_row, text="Self-Play Train", command=self._nes_self_play_train)
        self.nes_selfplay_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.nes_stop_play_btn = ttk.Button(play_row, text="Stop", command=self._nes_stop_play, state=tk.DISABLED)
        self.nes_stop_play_btn.pack(side=tk.LEFT)

        play_row2 = ttk.Frame(play_frame)
        play_row2.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(play_row2, text="Iterations:").pack(side=tk.LEFT, padx=(0, 4))
        self.nes_selfplay_iters_var = tk.IntVar(value=100)
        ttk.Spinbox(play_row2, from_=10, to=100000, textvariable=self.nes_selfplay_iters_var, width=8).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(play_row2, text="Curiosity:").pack(side=tk.LEFT, padx=(0, 4))
        self.nes_curiosity_var = tk.StringVar(value="0.2")
        ttk.Entry(play_row2, textvariable=self.nes_curiosity_var, width=6).pack(side=tk.LEFT)

        # Training
        train_frame = ttk.LabelFrame(tab, text="RL Training (PPO + Curiosity)")
        train_frame.pack(fill=tk.X, padx=12, pady=(0, 12))

        row3b = ttk.Frame(train_frame)
        row3b.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row3b, text="Iterations:").pack(side=tk.LEFT, padx=(0, 4))
        self.nes_epochs_var = tk.IntVar(value=100)
        ttk.Spinbox(row3b, from_=1, to=10000, textvariable=self.nes_epochs_var, width=6).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(row3b, text="LR:").pack(side=tk.LEFT, padx=(0, 4))
        self.nes_lr_var = tk.StringVar(value="2.5e-4")
        ttk.Entry(row3b, textvariable=self.nes_lr_var, width=10).pack(side=tk.LEFT)

        btn_row2 = ttk.Frame(train_frame)
        btn_row2.pack(fill=tk.X, padx=8, pady=(0, 8))
        self.nes_train_btn = ttk.Button(btn_row2, text="Start RL Training", command=self._nes_start_training)
        self.nes_train_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.nes_stop_train_btn = ttk.Button(btn_row2, text="Stop", command=self._nes_stop_training, state=tk.DISABLED)
        self.nes_stop_train_btn.pack(side=tk.LEFT)

        self.nes_train_progress = ttk.Progressbar(train_frame, mode="determinate", length=400)
        self.nes_train_progress.pack(padx=8, pady=(0, 8), fill=tk.X)

        # NES model info
        nes_params = sum(p.numel() for p in self.nes_model.parameters())
        row3c = ttk.Frame(train_frame)
        row3c.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(row3c, text=f"NES Model: {nes_params:,} params (Nature CNN + ICM)", style="Status.TLabel").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(row3c, text="Load Checkpoint", command=self._load_nes_checkpoint).pack(side=tk.LEFT)

        # Log
        self.nes_log = scrolledtext.ScrolledText(
            tab, width=60, height=8,
            bg="#181825", fg="#cdd6f4", insertbackground="#cdd6f4",
            font=("Consolas", 9), state=tk.DISABLED, wrap=tk.WORD
        )
        self.nes_log.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

    # ── Settings Tab ─────────────────────────────────────────────
    def _build_settings_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="  Settings  ")

        # Hardware info
        hw_frame = ttk.LabelFrame(tab, text="Hardware")
        hw_frame.pack(fill=tk.X, padx=12, pady=12)
        hw = detect_hardware()
        for key, val in hw.items():
            ttk.Label(hw_frame, text=f"{key}: {val}").pack(anchor=tk.W, padx=8, pady=2)

        # API keys
        api_frame = ttk.LabelFrame(tab, text="API Keys (for planning fallback)")
        api_frame.pack(fill=tk.X, padx=12, pady=(0, 12))

        row1 = ttk.Frame(api_frame)
        row1.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row1, text="Gemini API Key:").pack(side=tk.LEFT, padx=(0, 4))
        self.gemini_key_var = tk.StringVar(value=self.config.gemini_api_key or "")
        ttk.Entry(row1, textvariable=self.gemini_key_var, width=40, show="*").pack(side=tk.LEFT, fill=tk.X, expand=True)

        row2 = ttk.Frame(api_frame)
        row2.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(row2, text="Groq API Key:").pack(side=tk.LEFT, padx=(0, 4))
        self.groq_key_var = tk.StringVar(value=self.config.groq_api_key or "")
        ttk.Entry(row2, textvariable=self.groq_key_var, width=40, show="*").pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(api_frame, text="Save Keys", command=self._save_keys).pack(padx=8, pady=(0, 8))

        # Agent config
        cfg_frame = ttk.LabelFrame(tab, text="Agent Config")
        cfg_frame.pack(fill=tk.X, padx=12, pady=(0, 12))

        row3 = ttk.Frame(cfg_frame)
        row3.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row3, text="Max steps:").pack(side=tk.LEFT, padx=(0, 4))
        self.max_steps_var = tk.IntVar(value=self.config.max_steps_per_task)
        ttk.Spinbox(row3, from_=1, to=10000, textvariable=self.max_steps_var, width=8).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(row3, text="PS timeout (s):").pack(side=tk.LEFT, padx=(0, 4))
        self.ps_timeout_var = tk.IntVar(value=self.config.powershell_timeout)
        ttk.Spinbox(row3, from_=1, to=300, textvariable=self.ps_timeout_var, width=6).pack(side=tk.LEFT)

        self.confirm_destructive_var = tk.BooleanVar(value=self.config.safety_confirm_destructive)
        ttk.Checkbutton(
            cfg_frame, text="Confirm destructive commands",
            variable=self.confirm_destructive_var
        ).pack(anchor=tk.W, padx=8, pady=(0, 8))

        # Model info
        model_frame = ttk.LabelFrame(tab, text="Model")
        model_frame.pack(fill=tk.X, padx=12, pady=(0, 12))
        total_params = sum(p.numel() for p in self.model.parameters())
        ttk.Label(model_frame, text=f"Parameters: {total_params:,}").pack(anchor=tk.W, padx=8, pady=2)
        ttk.Label(model_frame, text=f"Device: {self.config.device}").pack(anchor=tk.W, padx=8, pady=2)

        load_row = ttk.Frame(model_frame)
        load_row.pack(fill=tk.X, padx=8, pady=(2, 8))
        ttk.Button(load_row, text="Load Checkpoint", command=self._load_checkpoint).pack(side=tk.LEFT, padx=(0, 4))
        self.checkpoint_label = ttk.Label(load_row, text="No checkpoint loaded", style="Status.TLabel")
        self.checkpoint_label.pack(side=tk.LEFT)

    # ── Preview ──────────────────────────────────────────────────
    def _update_preview(self) -> None:
        try:
            img = self.desktop.capture_screenshot()
            img = img.resize((self.PREVIEW_W, self.PREVIEW_H), Image.BILINEAR)
            self._preview_image = ImageTk.PhotoImage(img)
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self._preview_image)
        except Exception:
            pass
        self.root.after(500, self._update_preview)

    # ── Logging ──────────────────────────────────────────────────
    def _log(self, text: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, text + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _train_log_msg(self, text: str) -> None:
        self.train_log.configure(state=tk.NORMAL)
        self.train_log.insert(tk.END, text + "\n")
        self.train_log.see(tk.END)
        self.train_log.configure(state=tk.DISABLED)

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    # ── Confirm callback for destructive commands ────────────────
    def _confirm_command(self, command: str) -> bool:
        return messagebox.askyesno(
            "Destructive Command",
            f"The agent wants to execute a potentially destructive command:\n\n{command}\n\nAllow?",
        )

    # ── Run agent ────────────────────────────────────────────────
    def _on_run(self) -> None:
        task = self.task_entry.get().strip()
        if not task:
            messagebox.showwarning("No Task", "Enter a task description.")
            return

        self._running = True
        self._killed = False
        self._step_count = 0
        self.run_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self._set_status(f"Running: {task}")
        self._log(f"--- Starting task: {task} ---")

        self.config.max_steps_per_task = self.max_steps_var.get()
        self.config.powershell_timeout = self.ps_timeout_var.get()
        self.config.safety_confirm_destructive = self.confirm_destructive_var.get()

        thread = threading.Thread(target=self._run_agent, args=(task,), daemon=True)
        thread.start()

    def _run_agent(self, task: str) -> None:
        action_history: list[Action] = []
        consecutive_waits = 0

        for step in range(self.config.max_steps_per_task):
            if self._killed or not self._running:
                break

            try:
                obs = build_observation(self.desktop, task, action_history, step)
                action = self.model.predict(obs)

                self._step_count = step + 1
                self.root.after(0, self._update_step_ui, action)

                executed = self._execute_action(action)
                action_history.append(action)

                log_line = f"[{step}] {action.action_type.name}"
                if action.action_type == ActionType.CLICK:
                    log_line += f" ({action.x:.2f}, {action.y:.2f})"
                elif action.action_type == ActionType.TYPE:
                    log_line += f' "{action.text[:30]}"'
                elif action.action_type == ActionType.POWERSHELL:
                    log_line += f" {action.powershell_command[:40]}"
                if not executed:
                    log_line += " [BLOCKED]"
                self.root.after(0, self._log, log_line)

                if action.action_type == ActionType.WAIT:
                    consecutive_waits += 1
                    if consecutive_waits >= 3:
                        self.root.after(0, self._log, "3 consecutive WAITs — task complete")
                        break
                else:
                    consecutive_waits = 0

            except Exception as e:
                self.root.after(0, self._log, f"Error: {e}")
                break

        self.root.after(0, self._on_run_complete)

    def _execute_action(self, action: Action) -> bool:
        try:
            if action.action_type == ActionType.CLICK:
                self.desktop.click(action.x, action.y, action.button)
            elif action.action_type == ActionType.TYPE:
                self.desktop.type_text(action.text)
            elif action.action_type == ActionType.KEY:
                self.desktop.press_key(action.key_combo)
            elif action.action_type == ActionType.SCROLL:
                self.desktop.scroll(action.x, action.y, action.scroll_direction, action.scroll_amount)
            elif action.action_type == ActionType.POWERSHELL:
                result = self.ps_executor.execute(action.powershell_command)
                return result.was_confirmed
            elif action.action_type == ActionType.WAIT:
                time.sleep(self.config.screen_capture_interval)
            return True
        except Exception:
            return False

    def _update_step_ui(self, action: Action) -> None:
        self.step_label.configure(text=f"Steps: {self._step_count}")
        self.action_label.configure(text=f"Action: {action.action_type.name}")

    def _on_run_complete(self) -> None:
        self._running = False
        self.run_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self._set_status("Idle")
        self._log(f"--- Task complete ({self._step_count} steps) ---\n")

    def _on_stop(self) -> None:
        self._killed = True
        self._running = False
        self._set_status("Stopping...")
        self._log("Kill switch activated")

    # ── Recording ────────────────────────────────────────────────
    def _browse_record_dir(self) -> None:
        d = filedialog.askdirectory()
        if d:
            self.record_dir_var.set(d)

    def _on_record_start(self) -> None:
        task = self.record_task_entry.get().strip()
        if not task:
            messagebox.showwarning("No Task", "Enter a task description for the demo.")
            return

        self._recording = True
        self._record_frame_count = 0
        self.record_btn.configure(state=tk.DISABLED)
        self.record_stop_btn.configure(state=tk.NORMAL)
        self.record_status.configure(text="Recording...")

        self.recorder = DemonstrationRecorder(self.config)
        save_dir = Path(self.record_dir_var.get()) / f"demo_{int(time.time())}"
        self.recorder.start_recording(task, save_dir)

        self._start_mouse_listener()

    def _start_mouse_listener(self) -> None:
        try:
            from pynput import mouse

            def on_click(x: int, y: int, button: mouse.Button, pressed: bool) -> None:
                if pressed and self._recording and self.recorder:
                    w, h = self.recorder.desktop.get_screen_resolution()
                    action = Action(
                        action_type=ActionType.CLICK,
                        x=x / w,
                        y=y / h,
                        button="left" if button == mouse.Button.left else "right",
                    )
                    self.recorder.record_action(action)
                    self._record_frame_count += 1
                    self.root.after(0, self._update_record_count)

            self._mouse_listener = mouse.Listener(on_click=on_click)
            self._mouse_listener.start()
        except ImportError:
            self.record_status.configure(text="pynput not available")

    def _update_record_count(self) -> None:
        self.record_count_label.configure(text=f"Frames captured: {self._record_frame_count}")

    def _on_record_stop(self) -> None:
        self._recording = False
        if hasattr(self, "_mouse_listener"):
            self._mouse_listener.stop()
        if self.recorder:
            path = self.recorder.stop_recording()
            self.record_status.configure(text=f"Saved to {path}")
        self.record_btn.configure(state=tk.NORMAL)
        self.record_stop_btn.configure(state=tk.DISABLED)

    # ── Training ─────────────────────────────────────────────────
    def _browse_train_dir(self) -> None:
        d = filedialog.askdirectory()
        if d:
            self.train_dir_var.set(d)

    def _on_train(self) -> None:
        data_dir = Path(self.train_dir_var.get())
        if not data_dir.exists():
            messagebox.showwarning("Not Found", f"Data directory not found: {data_dir}")
            return

        demo_dirs = [d for d in data_dir.iterdir() if d.is_dir() and (d / "metadata.json").exists()]
        if not demo_dirs:
            messagebox.showwarning("No Demos", f"No demonstrations found in {data_dir}")
            return

        self.train_btn.configure(state=tk.DISABLED)
        self.train_status.configure(text="Training...")
        self.train_progress["value"] = 0

        epochs = self.epochs_var.get()
        lr = float(self.lr_var.get())
        self._train_log_msg(f"Found {len(demo_dirs)} demos, {epochs} epochs, lr={lr}")

        thread = threading.Thread(
            target=self._run_training, args=(demo_dirs, epochs, lr), daemon=True
        )
        thread.start()

    def _run_training(self, demo_dirs: list[Path], epochs: int, lr: float) -> None:
        try:
            dataset = DemonstrationDataset(demo_dirs)
            self.root.after(0, self._train_log_msg, f"Dataset: {len(dataset)} samples")

            save_dir = Path("training_output")
            trainer = SupervisedTrainer(device="cpu")

            from torch.utils.data import DataLoader
            import torch

            model = self.model.to(torch.device("cpu"))
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            action_type_loss_fn = torch.nn.CrossEntropyLoss()
            coord_loss_fn = torch.nn.MSELoss()
            dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

            checkpoint_dir = save_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            for epoch in range(epochs):
                if not self._running_training:
                    break
                epoch_loss = 0.0
                num_batches = 0
                for batch in dataloader:
                    screenshots, task_tokens, hist_tokens, targets = batch
                    out = model(screenshots, task_tokens, hist_tokens)
                    target_at = targets[:, 0].long()
                    target_coords = targets[:, 1:3]
                    at_loss = action_type_loss_fn(out["action_type_logits"], target_at)
                    c_loss = coord_loss_fn(out["click_coords"], target_coords)
                    total = at_loss + 0.5 * c_loss
                    optimizer.zero_grad()
                    total.backward()
                    optimizer.step()
                    epoch_loss += total.item()
                    num_batches += 1

                avg = epoch_loss / max(num_batches, 1)
                pct = int((epoch + 1) / epochs * 100)
                self.root.after(0, self._update_training_progress, epoch, epochs, avg, pct)

                torch.save(model.state_dict(), checkpoint_dir / f"epoch_{epoch}.pth")

            self.root.after(0, self._on_training_complete)
        except Exception as e:
            self.root.after(0, self._train_log_msg, f"Error: {e}")
            self.root.after(0, self._on_training_complete)

    _running_training = True

    def _update_training_progress(self, epoch: int, total: int, loss: float, pct: int) -> None:
        self.train_progress["value"] = pct
        self._train_log_msg(f"Epoch {epoch+1}/{total} — loss: {loss:.4f}")

    def _on_training_complete(self) -> None:
        self.train_btn.configure(state=tk.NORMAL)
        self.train_status.configure(text="Complete")
        self._train_log_msg("Training complete. Checkpoints in training_output/checkpoints/")

    # ── Settings actions ─────────────────────────────────────────
    def _save_keys(self) -> None:
        gk = self.gemini_key_var.get().strip()
        self.config.gemini_api_key = gk if gk else None
        grk = self.groq_key_var.get().strip()
        self.config.groq_api_key = grk if grk else None
        messagebox.showinfo("Saved", "API keys updated for this session.")

    def _load_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("PyTorch Checkpoint", "*.pth"), ("All Files", "*.*")]
        )
        if path:
            import torch
            self.model.load_state_dict(torch.load(path, weights_only=True))
            self.checkpoint_label.configure(text=Path(path).name)
            messagebox.showinfo("Loaded", f"Checkpoint loaded: {Path(path).name}")

    # ── NES handlers ───────────────────────────────────────────────
    def _nes_log_msg(self, text: str) -> None:
        self.nes_log.configure(state=tk.NORMAL)
        self.nes_log.insert(tk.END, text + "\n")
        self.nes_log.see(tk.END)
        self.nes_log.configure(state=tk.DISABLED)

    def _get_selected_game(self) -> str | None:
        """Get the game identifier — ROM path if set, otherwise built-in game name."""
        rom = self.nes_rom_var.get().strip()
        if rom and Path(rom).exists() and Path(rom).suffix.lower() == ".nes":
            ok, msg = NESEnv.check_rom_compatibility(rom)
            if not ok:
                messagebox.showerror("Invalid ROM", msg)
                return None
            # Check if it needs external emulator
            mapper = NESEnv.get_rom_mapper(rom)
            if mapper is not None and mapper not in NESEnv.SUPPORTED_MAPPERS:
                emu = self.nes_emu_var.get().strip()
                if not emu or not Path(emu).exists():
                    messagebox.showwarning(
                        "Emulator Required",
                        f"ROM uses mapper {mapper} which needs an external emulator.\n"
                        f"Set your emulator path (e.g. Mesen.exe) in the Emulator field."
                    )
                    return None
            return rom
        game = self.nes_game_var.get()
        if game:
            return game
        return None

    def _make_env(self, game: str) -> NESEnv | ExternalNESEnv:
        """Create the right environment type based on ROM compatibility."""
        if NESEnv.is_rom_file(game):
            mapper = NESEnv.get_rom_mapper(game)
            if mapper is not None and mapper not in NESEnv.SUPPORTED_MAPPERS:
                emu = self.nes_emu_var.get().strip()
                return ExternalNESEnv(rom_path=game, emulator_path=emu)
        return NESEnv(game=game)

    def _browse_nes_rom(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("NES ROM", "*.nes"), ("All Files", "*.*")]
        )
        if path:
            self.nes_rom_var.set(path)
            ok, msg = NESEnv.check_rom_compatibility(path)
            self._nes_log_msg(f"ROM selected: {Path(path).name}")
            self._nes_log_msg(f"  {msg}")

    def _browse_nes_emu(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("Executable", "*.exe"), ("All Files", "*.*")]
        )
        if path:
            self.nes_emu_var.set(path)
            self._nes_log_msg(f"Emulator set: {Path(path).name}")

    def _refresh_nes_games(self) -> None:
        games = NESEnv.list_games()
        self.nes_game_combo["values"] = games
        if games:
            self.nes_game_combo.current(0)
        self._nes_log_msg(f"Found {len(games)} games available")


    def _nes_watch_play(self) -> None:
        game = self._get_selected_game()
        if not game:
            messagebox.showwarning("No Game", "Select a game or load a ROM first.")
            return

        self._nes_playing = True
        self.nes_watch_btn.configure(state=tk.DISABLED)
        self.nes_selfplay_btn.configure(state=tk.DISABLED)
        self.nes_stop_play_btn.configure(state=tk.NORMAL)
        self._set_status(f"Watching AI play: {game}")
        self._nes_log_msg(f"Opening live viewer for {game}...")

        def _play() -> None:
            try:
                from computer_agent.viewer import NESViewer
                viewer = NESViewer(
                    self.nes_model, game=game,
                    env_factory=lambda: self._make_env(game),
                )
                self._nes_viewer = viewer
                viewer.run()
            except Exception as e:
                self.root.after(0, self._nes_log_msg, f"Viewer error: {e}")
            finally:
                self.root.after(0, self._nes_play_done)

        threading.Thread(target=_play, daemon=True).start()

    def _nes_self_play_train(self) -> None:
        game = self._get_selected_game()
        if not game:
            messagebox.showwarning("No Game", "Select a game or load a ROM first.")
            return

        iters = self.nes_selfplay_iters_var.get()
        curiosity = float(self.nes_curiosity_var.get())

        self._nes_playing = True
        self.nes_watch_btn.configure(state=tk.DISABLED)
        self.nes_selfplay_btn.configure(state=tk.DISABLED)
        self.nes_stop_play_btn.configure(state=tk.NORMAL)
        self._set_status(f"Self-play training: {game}")
        self._nes_log_msg(f"Starting self-play loop: {game}, {iters} iterations, curiosity={curiosity}")

        def _selfplay() -> None:
            try:
                loop = SelfPlayLoop(
                    game=game,
                    curiosity_coef=curiosity,
                )
                self.nes_model = loop.get_model()

                def _progress(step: int, total: int, metrics: dict) -> None:
                    if not self._nes_playing:
                        return
                    reward = metrics.get("total_reward", 0)
                    intrinsic = metrics.get("intrinsic_reward", 0)
                    msg = f"Iter {step+1}/{total} — reward: {reward:.1f}, curiosity: {intrinsic:.1f}"
                    self.root.after(0, self._nes_log_msg, msg)

                loop.train_run(iterations=iters, progress_callback=_progress)
                stats = loop.get_stats()
                self.root.after(0, self._nes_log_msg,
                    f"Self-play done! Total episodes: {stats['total_episodes']}, best reward: {stats['best_reward']:.1f}")
            except Exception as e:
                self.root.after(0, self._nes_log_msg, f"Self-play error: {e}")
            finally:
                self.root.after(0, self._nes_play_done)

        threading.Thread(target=_selfplay, daemon=True).start()

    def _nes_stop_play(self) -> None:
        self._nes_playing = False
        if hasattr(self, "_nes_viewer"):
            self._nes_viewer.stop()
        self._nes_log_msg("Stopping...")

    def _nes_play_done(self) -> None:
        self._nes_playing = False
        self.nes_watch_btn.configure(state=tk.NORMAL)
        self.nes_selfplay_btn.configure(state=tk.NORMAL)
        self.nes_stop_play_btn.configure(state=tk.DISABLED)
        self._set_status("Idle")

    def _nes_start_training(self) -> None:
        game = self._get_selected_game()
        if not game:
            messagebox.showwarning("No Game", "Select a game for RL training.")
            return

        epochs = self.nes_epochs_var.get()
        lr = float(self.nes_lr_var.get())
        self._nes_log_msg(f"Starting RL training: {game}, {epochs} iterations, lr={lr}")

        self._nes_training = True
        self.nes_train_btn.configure(state=tk.DISABLED)
        self.nes_stop_train_btn.configure(state=tk.NORMAL)
        self.nes_train_progress["value"] = 0
        self._set_status("NES Training...")

        def _progress(step: int, total: int, info: object) -> None:
            pct = (step + 1) / total * 100
            if isinstance(info, dict):
                reward = info.get("total_reward", 0)
                intrinsic = info.get("intrinsic_reward", 0)
                msg = f"Iter {step+1}/{total} — reward: {reward:.1f}, curiosity: {intrinsic:.1f}"
            else:
                msg = f"Step {step+1}/{total}"
            self.root.after(0, self._nes_log_msg, msg)
            self.root.after(0, lambda: self.nes_train_progress.configure(value=pct))

        def _train_rl() -> None:
            try:
                save_dir = Path("training_output") / "nes_rl"
                trainer = NESRLTrainer(
                    self.nes_model, game=game, lr=lr,
                    env_factory=lambda: self._make_env(game),
                )
                history = trainer.train(
                    num_iterations=epochs, save_dir=save_dir / "checkpoints",
                    progress_callback=_progress
                )
                last = history[-1] if history else {}
                self.root.after(0, self._nes_log_msg,
                    f"RL training complete! Final reward: {last.get('total_reward', 0):.1f}")
            except Exception as e:
                self.root.after(0, self._nes_log_msg, f"Training error: {e}")
            finally:
                self.root.after(0, self._nes_training_done)

        threading.Thread(target=_train_rl, daemon=True).start()

    def _nes_stop_training(self) -> None:
        self._nes_training = False
        self._nes_log_msg("Stopping after current step...")

    def _nes_training_done(self) -> None:
        self._nes_training = False
        self.nes_train_btn.configure(state=tk.NORMAL)
        self.nes_stop_train_btn.configure(state=tk.DISABLED)
        self._set_status("Idle")

    def _load_nes_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("PyTorch Checkpoint", "*.pth"), ("All Files", "*.*")]
        )
        if path:
            import torch as _torch
            self.nes_model.load_state_dict(_torch.load(path, weights_only=True))
            self._nes_log_msg(f"Loaded NES checkpoint: {Path(path).name}")

    # ── Run ──────────────────────────────────────────────────────
    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    app = AgentGUI()
    app.run()


if __name__ == "__main__":
    main()
