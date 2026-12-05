"""Live pygame windows for the RAM-learning NES agent.

* watch_policy   — the trained agent plays at real-time speed; the side panel
                   shows what it has learned about the game's memory, live.
* watch_training — shows env 0 of a running NESTrainer plus training metrics.
* record_demo    — you play (arrows, X = A, Z = B, Enter = Start, RShift =
                   Select); the run is saved as a demo the trainer learns from.

Esc or closing the window stops any of them.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from computer_agent.agent.ram_analyzer import EpisodeTracker, RamAnalyzer
from computer_agent.agent.ram_policy import ActorCritic
from computer_agent.agent.ram_probe import load_or_build_profile
from computer_agent.environment.ram_env import BUTTON_BITS, RamEnvConfig, RamNESEnv, byte_to_buttons, resolve_rom
from computer_agent.training.demos import Demo

GAME_W, GAME_H = 512, 480
PANEL_W = 300
_WHITE, _YELLOW, _GREEN, _GREY, _CYAN, _RED = (240, 240, 240), (255, 220, 80), (120, 230, 120), (160, 160, 170), (120, 210, 255), (255, 110, 110)


def _pygame():
    try:
        import pygame
    except ImportError as e:
        raise ImportError("pygame required: pip install pygame") from e
    return pygame


class _Window:
    def __init__(self, title: str) -> None:
        self.pg = _pygame()
        self.pg.init()
        self.screen = self.pg.display.set_mode((GAME_W + PANEL_W, GAME_H))
        self.pg.display.set_caption(title)
        self.font = self.pg.font.Font(None, 22)
        self.small = self.pg.font.Font(None, 18)
        self.clock = self.pg.time.Clock()

    def closed(self) -> bool:
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT:
                return True
            if event.type == self.pg.KEYDOWN and event.key == self.pg.K_ESCAPE:
                return True
        return False

    def draw(self, rgb: np.ndarray | None, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
        self.screen.fill((18, 18, 28))
        if rgb is not None:
            surf = self.pg.surfarray.make_surface(np.ascontiguousarray(np.transpose(rgb, (1, 0, 2))))
            self.screen.blit(self.pg.transform.scale(surf, (GAME_W, GAME_H)), (0, 0))
        y = 10
        for text, color in lines:
            font = self.small if text.startswith("  ") else self.font
            self.screen.blit(font.render(text, True, color), (GAME_W + 12, y))
            y += 18 if text.startswith("  ") else 24
        self.pg.display.flip()

    def close(self) -> None:
        self.pg.quit()


def _memory_lines(analyzer: RamAnalyzer, ram: np.ndarray) -> list[tuple[str, tuple[int, int, int]]]:
    lines: list[tuple[str, tuple[int, int, int]]] = [("What it learned from RAM", _CYAN)]
    if analyzer.position_bytes:
        vals = ", ".join(f"{a:03X}={ram[a]}" for a in analyzer.position_bytes)
        lines.append((f"  position: {vals}", _WHITE))
    if analyzer.context_bytes:
        vals = ", ".join(f"{a:03X}={ram[a]}" for a in analyzer.context_bytes)
        lines.append((f"  area/page: {vals}", _WHITE))
    if analyzer.lives_byte is not None:
        lines.append((f"  lives: {analyzer.lives_byte:03X}={ram[analyzer.lives_byte]}", _WHITE))
    else:
        lines.append(("  lives: not found yet", _GREY))
    groups = analyzer.objective_groups[:6]
    if groups:
        for g in groups:
            lines.append((f"  goal {g[0]:03X}{'..' if len(g) > 1 else ''}: {' '.join(str(ram[a]) for a in g)}", _WHITE))
    else:
        lines.append(("  goals: none found yet", _GREY))
    lines.append((f"  clock bytes ignored: {int(analyzer.clock.sum() + analyzer.autonomous.sum())}", _GREY))
    return lines


def _game_dir(game: str, out_dir: str) -> Path:
    from computer_agent.training.ppo import game_slug

    return Path(out_dir) / game_slug(game)


def watch_policy(
    game: str,
    out_dir: str = "training_output/nes",
    greedy: bool = False,
    speed: float = 1.0,
    stop: threading.Event | None = None,
    log: Callable[[str], None] = print,
) -> None:
    """Watch the best saved policy for a game play in real time."""
    gdir = _game_dir(game, out_dir)
    rom = resolve_rom(game)
    profile = load_or_build_profile(rom, gdir / "profile.json")
    analyzer = RamAnalyzer(max_envs=1)
    if not analyzer.load(gdir / "analyzer"):
        analyzer.set_positions(profile.position_bytes, profile.position_distinct)
        analyzer.set_autonomous(profile.autonomous_bytes)

    model: ActorCritic | None = None
    label = "untrained (random play)"
    for name in ("best.pt", "latest.pt"):
        if (gdir / name).exists():
            model, ckpt = ActorCritic.load(str(gdir / name))
            if model.config.num_actions != len(profile.actions):
                model = None
                continue
            steps = ckpt.get("stats", {}).get("global_step", 0)
            label = f"{name} ({steps:,} training steps)"
            break
    if model is not None and model.config.use_pixels:
        log("Pixel policies are watched during training; this viewer uses RAM-only policies.")
        model = None
    log(f"Watching {rom.name}: {label}")

    win = _Window(f"NES AI - {rom.stem}")
    env = RamNESEnv(rom, RamEnvConfig(sticky_prob=0.0), actions=profile.actions)
    env.boot(profile.boot_sequence)
    tracker = EpisodeTracker(analyzer, 1)
    rng = np.random.default_rng()
    episode, best = 1, float("-inf")
    try:
        s = env.reset()
        ram, prev = s.ram, s.ram
        tracker.start(0, ram)
        ep_obj = ep_steps = 0
        ep_cells = 1
        while not (stop and stop.is_set()) and not win.closed():
            if model is None:
                a = int(rng.integers(len(profile.actions)))
            else:
                a = int(model.act(torch.from_numpy(ram[None]), torch.from_numpy(prev[None]), greedy=greedy)[0])
            s = env.step(a)
            fb = tracker.step(ram[None], s.ram[None])
            ep_obj += float(fb["objective"][0])
            ep_cells += int(fb["new_cell"][0])
            ep_steps += 1
            prev, ram = ram, s.ram
            lines = [
                (f"Episode {episode}", _WHITE),
                (f"Goal events: {ep_obj:+.0f}   best: {best:+.0f}" if best > float("-inf") else f"Goal events: {ep_obj:+.0f}", _YELLOW),
                (f"New places: {ep_cells}   steps: {ep_steps}", _GREEN),
                (f"Buttons: {'+'.join(byte_to_buttons(s.button)) or '-'}", _GREY),
                (f"Policy: {label}", _GREY),
                ("", _WHITE),
                *_memory_lines(analyzer, ram),
            ]
            win.draw(env.screen, lines)
            win.clock.tick(max(1, int(60 / env.config.frame_skip * speed)))
            if fb["life_lost"][0] or fb["stalled"][0] or s.truncated:
                best = max(best, ep_obj)
                episode += 1
                s = env.reset()
                ram, prev = s.ram, s.ram
                tracker.start(0, ram)
                ep_obj = ep_steps = 0
                ep_cells = 1
    finally:
        env.close()
        win.close()


def watch_training(trainer, stop: threading.Event | None = None) -> None:
    """Show env 0 of a running NESTrainer (in another thread) with its metrics."""
    win = _Window(f"NES AI training - {trainer.rom.stem}")
    try:
        while not (stop and stop.is_set()) and not win.closed():
            m = trainer.last_metrics
            lines = [("Training live (env 1 of %d)" % trainer.cfg.num_envs, _CYAN)]
            if m:
                lines += [
                    (f"Steps: {m['global_step']:,}  ({m['steps_per_sec']:.0f}/s)", _WHITE),
                    (f"Recent goal events/ep: {m.get('recent_objective', 0):+.2f}", _YELLOW),
                    (f"Recent new places/ep: {m.get('recent_cells', 0):.1f}", _GREEN),
                    (f"Lives lost/ep: {m.get('recent_life_lost', 0):.0%}", _RED),
                    (f"Go-Explore cells: {m['archive_cells']:,}", _WHITE),
                    (f"Entropy {m['entropy']:.2f}  KL {m['approx_kl']:.4f}", _GREY),
                    (f"Curiosity {m['reward_int_mean']:.3f}", _GREY),
                ]
            else:
                lines.append(("Collecting the first rollout...", _GREY))
            lines.append(("", _WHITE))
            screen = trainer.latest_screen
            lines += [
                ("What it learned from RAM", _CYAN),
                (f"  position bytes: {', '.join(f'{a:03X}' for a in trainer.analyzer.position_bytes) or '-'}", _WHITE),
                (f"  lives byte: {'-' if trainer.analyzer.lives_byte is None else f'{trainer.analyzer.lives_byte:03X}'}", _WHITE),
                (f"  goal groups: {len(trainer.analyzer.objective_groups)}", _WHITE),
            ]
            win.draw(screen, lines)
            win.clock.tick(30)
    finally:
        win.close()
        if stop is not None:
            stop.set()


_KEYMAP = {
    "UP": "K_UP", "DOWN": "K_DOWN", "LEFT": "K_LEFT", "RIGHT": "K_RIGHT",
    "A": "K_x", "B": "K_z", "START": "K_RETURN", "SELECT": "K_RSHIFT",
}


def record_demo(
    game: str,
    out_dir: str = "training_output/nes",
    stop: threading.Event | None = None,
    log: Callable[[str], None] = print,
) -> Path | None:
    """Play the game yourself; saves a demo the trainer learns from next run."""
    pg = _pygame()
    gdir = _game_dir(game, out_dir)
    rom = resolve_rom(game)
    profile = load_or_build_profile(rom, gdir / "profile.json")
    env = RamNESEnv(rom, RamEnvConfig(sticky_prob=0.0))
    env.boot(profile.boot_sequence)
    env.reset()
    win = _Window(f"Record demo - {rom.stem}  (arrows, X=A, Z=B, Enter=Start, Esc=finish)")
    keys = {name: getattr(pg, k) for name, k in _KEYMAP.items()}
    buttons: list[int] = []
    t0 = time.time()
    try:
        while not (stop and stop.is_set()) and not win.closed():
            pressed = pg.key.get_pressed()
            b = 0
            for name, key in keys.items():
                if pressed[key]:
                    b |= BUTTON_BITS[name]
            for _ in range(env.config.frame_skip):
                env.frame_advance(b)
            buttons.append(b)
            win.draw(env.screen, [
                ("Recording demo", _RED),
                (f"Steps: {len(buttons)}  ({time.time() - t0:.0f}s)", _WHITE),
                (f"Buttons: {'+'.join(byte_to_buttons(b)) or '-'}", _GREY),
                ("", _WHITE),
                ("Esc / close to save.", _GREY),
                ("The AI learns your goals and", _GREY),
                ("routes from this next time", _GREY),
                ("it trains.", _GREY),
            ])
            win.clock.tick(60 // env.config.frame_skip)
    finally:
        env.close()
        win.close()
    if len(buttons) < 30:
        log("Demo too short; not saved.")
        return None
    path = gdir / "demos" / f"demo_{time.strftime('%Y%m%d_%H%M%S')}.json"
    Demo(profile.rom_sha1, profile.boot_sequence, buttons, env.config.frame_skip).save(path)
    log(f"Saved demo with {len(buttons)} steps to {path}")
    return path
