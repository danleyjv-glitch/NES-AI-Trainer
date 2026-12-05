"""Run several RamNESEnv emulators in parallel, one per worker process.

Each worker boots the same ROM with the same boot sequence, so every env
shares an identical start state and any recorded button trajectory replays
identically in any of them (needed for Go-Explore returns).
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from computer_agent.environment.ram_env import EnvStep, RamEnvConfig, RamNESEnv


@dataclass
class VecStep:
    ram: np.ndarray  # (N, 2048) uint8
    frames: np.ndarray | None  # (N, size, size) uint8
    buttons: np.ndarray  # (N,) uint8, executed controller bytes
    truncated: np.ndarray  # (N,) bool
    screen: np.ndarray | None  # (240, 256, 3) RGB of env 0, for live viewing


def _make_env(rom: str, config: RamEnvConfig, actions: Sequence[int], boot: Sequence[int], seed: int) -> RamNESEnv:
    env = RamNESEnv(rom, config, actions=actions, seed=seed)
    env.boot(boot)
    return env


def _worker(conn: Connection, rom: str, config: RamEnvConfig, actions: list[int], boot: list[int],
            seed: int, send_screen: bool) -> None:
    env = _make_env(rom, config, actions, boot, seed)
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "step":
                s = env.step(arg)
            elif cmd == "reset":
                s = env.reset(arg)
            elif cmd == "close":
                break
            else:
                raise ValueError(cmd)
            conn.send((s.ram, s.frame, s.button, s.truncated, env.screen.copy() if send_screen else None))
    finally:
        env.close()
        conn.close()


class _Batch:
    def __init__(self, n: int, pixels: bool) -> None:
        self.n = n
        self.pixels = pixels

    def collect(self, results: list[tuple]) -> VecStep:
        ram = np.stack([r[0] for r in results])
        frames = np.stack([r[1] for r in results]) if self.pixels else None
        buttons = np.array([r[2] for r in results], np.uint8)
        truncated = np.array([r[3] for r in results], bool)
        return VecStep(ram=ram, frames=frames, buttons=buttons, truncated=truncated, screen=results[0][4])


class VecRamEnv:
    """Subprocess-parallel emulators. Use num_envs=1 / SyncVecRamEnv for tests."""

    def __init__(
        self,
        rom: str | Path,
        num_envs: int,
        config: RamEnvConfig,
        actions: Sequence[int],
        boot_sequence: Sequence[int],
        seed: int = 0,
        send_screen: bool = True,
    ) -> None:
        self.num_envs = num_envs
        self.config = config
        self.actions = list(actions)
        self._batch = _Batch(num_envs, config.pixels)
        ctx = mp.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_worker,
                args=(child, str(rom), config, list(actions), list(boot_sequence), seed + i, send_screen and i == 0),
                daemon=True,
            )
            p.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(p)

    def reset(self, replays: Sequence[Sequence[int] | None] | None = None) -> VecStep:
        replays = replays or [None] * self.num_envs
        for c, r in zip(self._conns, replays):
            c.send(("reset", list(r) if r else None))
        return self._batch.collect([c.recv() for c in self._conns])

    def reset_some(self, replays: dict[int, Sequence[int] | None]) -> dict[int, tuple]:
        """Reset the given envs in parallel; returns {index: (ram, frame, button, truncated, screen)}."""
        for i, r in replays.items():
            self._conns[i].send(("reset", list(r) if r else None))
        return {i: self._conns[i].recv() for i in replays}

    def step(self, actions: np.ndarray) -> VecStep:
        for c, a in zip(self._conns, actions):
            c.send(("step", int(a)))
        return self._batch.collect([c.recv() for c in self._conns])

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self._conns.clear()
        self._procs.clear()


class SyncVecRamEnv:
    """Same interface as VecRamEnv, all emulators in this process."""

    def __init__(
        self,
        rom: str | Path,
        num_envs: int,
        config: RamEnvConfig,
        actions: Sequence[int],
        boot_sequence: Sequence[int],
        seed: int = 0,
        send_screen: bool = True,
    ) -> None:
        self.num_envs = num_envs
        self.config = config
        self.actions = list(actions)
        self._batch = _Batch(num_envs, config.pixels)
        self._send_screen = send_screen
        self.envs = [_make_env(str(rom), config, actions, boot_sequence, seed + i) for i in range(num_envs)]

    def _pack(self, i: int, s: EnvStep) -> tuple:
        screen = self.envs[0].screen.copy() if (self._send_screen and i == 0) else None
        return (s.ram, s.frame, s.button, s.truncated, screen)

    def reset(self, replays: Sequence[Sequence[int] | None] | None = None) -> VecStep:
        replays = replays or [None] * self.num_envs
        return self._batch.collect([self._pack(i, e.reset(r)) for i, (e, r) in enumerate(zip(self.envs, replays))])

    def reset_some(self, replays: dict[int, Sequence[int] | None]) -> dict[int, tuple]:
        return {i: self._pack(i, self.envs[i].reset(r)) for i, r in replays.items()}

    def step(self, actions: np.ndarray) -> VecStep:
        return self._batch.collect([self._pack(i, e.step(int(a))) for i, (e, a) in enumerate(zip(self.envs, actions))])

    def close(self) -> None:
        for e in self.envs:
            e.close()
