"""Learn a game's controls by experiment, using emulator save states.

From a saved state, hold each candidate button combination for a short time
and compare the resulting RAM. Bytes that end up different depending on the
button are under the player's control; combinations that leave RAM identical
in every probe are redundant for this game. The same test tells us when the
title screens are over: once directional input changes RAM, the game is live.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from computer_agent.environment.ram_env import (
    BUTTON_BITS,
    CANDIDATE_ACTIONS,
    MENU_BUTTONS,
    RamEnvConfig,
    RamNESEnv,
    resolve_rom,
)

PROBE_FRAMES = 20
SETTLE_FRAMES = 8
_DIRECTIONAL_PROBES = [
    BUTTON_BITS["RIGHT"],
    BUTTON_BITS["LEFT"],
    BUTTON_BITS["UP"],
    BUTTON_BITS["DOWN"],
    BUTTON_BITS["A"],
    BUTTON_BITS["B"],
]


@dataclass
class ProbeResult:
    base_ram: np.ndarray
    rams: dict[int, np.ndarray]  # button byte -> RAM after holding it

    def controllable_mask(self) -> np.ndarray:
        """Bytes whose value depends on which button was held."""
        stack = np.stack([self.base_ram] + list(self.rams.values()))
        return (stack != stack[0]).any(axis=0) if len(self.rams) > 1 else np.zeros(stack.shape[1], bool)

    def responsive_buttons(self, noop_ram: np.ndarray) -> list[int]:
        return [b for b, r in self.rams.items() if not np.array_equal(r, noop_ram)]


def probe(env: RamNESEnv, buttons: Sequence[int], frames: int = PROBE_FRAMES) -> ProbeResult:
    """Save state, then for each button: restore, hold it, let things settle, read RAM.

    Leaves the emulator at the saved state. Uses (and overwrites) the env's save slot.
    """
    env.save_state()
    base = env.ram
    rams: dict[int, np.ndarray] = {}
    for b in buttons:
        env.load_state()
        env.hold(b, frames)
        env.hold(0, SETTLE_FRAMES)
        rams[b] = env.ram
    env.load_state()
    return ProbeResult(base_ram=base, rams=rams)


def control_strength(env: RamNESEnv) -> tuple[int, ProbeResult]:
    """How many RAM bytes the d-pad/A/B change relative to doing nothing."""
    result = probe(env, [0] + _DIRECTIONAL_PROBES)
    noop = result.rams[0]
    differing = np.zeros_like(noop, dtype=bool)
    responsive = 0
    for b in _DIRECTIONAL_PROBES:
        diff = result.rams[b] != noop
        if diff.any():
            responsive += 1
        differing |= diff
    return (int(differing.sum()) if responsive >= 2 else 0), result


def hold_release(env: RamNESEnv, moves: Sequence[int], hold_frames: int = 30) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Counterfactual test from the current state: hold each button, then let go.

    Returns (persistent signed deltas per move, autonomous-byte mask, all RAMs seen).
    A delta is kept only where the byte stayed moved after release (positions do;
    velocities and animation decay). Autonomous bytes change the same way no matter
    which button is held, NOOP included (music, timers, RNG). Overwrites the save
    slot with the current state and leaves the env there.
    """
    from computer_agent.agent.ram_analyzer import signed_delta

    env.save_state()
    base = env.ram
    deltas: list[np.ndarray] = []
    released_all: list[np.ndarray] = []
    seen: list[np.ndarray] = []
    for b in [0, *moves]:
        env.load_state()
        env.hold(b, hold_frames)
        held = env.ram
        env.hold(0, hold_frames)
        released = env.ram
        seen += [held, released]
        released_all.append(released)
        if b == 0:
            continue
        d_hold = signed_delta(base, held).astype(np.float64)
        d_rel = signed_delta(base, released).astype(np.float64)
        persistent = (np.abs(d_hold) >= 3) & (np.sign(d_rel) == np.sign(d_hold)) & (np.abs(d_rel) >= 0.8 * np.abs(d_hold))
        deltas.append(np.where(persistent, d_rel, 0.0))
    env.load_state()
    stack = np.stack(released_all)
    autonomous = (stack == stack[0]).all(0) & (stack[0] != base)
    return np.stack(deltas), autonomous, seen


def _movement_bytes(dm: np.ndarray) -> np.ndarray:
    """Bytes moved opposite ways by different buttons (outside the 6502 stack)."""
    opposite = (dm > 0).any(0) & (dm < 0).any(0)
    opposite[0x100:0x200] = False
    return opposite


_DPAD = [BUTTON_BITS["RIGHT"], BUTTON_BITS["LEFT"], BUTTON_BITS["UP"], BUTTON_BITS["DOWN"]]


def discover_boot(
    env: RamNESEnv,
    min_control_bytes: int = 8,
    max_attempts: int = 40,
    wait_frames: int = 45,
    movement_waits: int = 15,
) -> list[int]:
    """Find a per-frame button sequence from power-on to the moment the player can move.

    Alternates START and A presses (menus need one or the other), waiting and
    re-testing control after each. Once buttons affect RAM at all, keeps waiting
    (intros, "get ready" drops) until the d-pad moves something and it stays
    moved. Returns the sequence; the env is left at the end of it.
    """
    env.power_on()
    seq: list[int] = [0] * 90
    env.run_buttons(seq)
    presses = [BUTTON_BITS["START"], BUTTON_BITS["START"], BUTTON_BITS["A"]]
    for attempt in range(max_attempts):
        for _ in range(4):  # re-test a few times: intro screens can take seconds
            strength, _ = control_strength(env)
            if strength >= min_control_bytes:
                controllable_at = list(seq)
                for _ in range(movement_waits):
                    dm, _, _ = hold_release(env, _DPAD)
                    if _movement_bytes(dm).any():
                        return seq
                    chunk = [0] * 30
                    env.run_buttons(chunk)
                    seq += chunk
                env.power_on()
                env.run_buttons(controllable_at)
                return controllable_at
            chunk = [0] * wait_frames
            env.run_buttons(chunk)
            seq += chunk
        press = presses[attempt % len(presses)]
        chunk = [press] * 4 + [0] * 20
        env.run_buttons(chunk)
        seq += chunk
    return seq


def _signature(env: RamNESEnv, button: int, frames: int) -> bytes:
    env.load_state()
    env.hold(button, frames)
    env.hold(0, SETTLE_FRAMES)
    return hashlib.sha1(env.ram.tobytes()).digest()


def prune_actions(
    env: RamNESEnv,
    boot_sequence: Sequence[int],
    candidates: Sequence[int] = CANDIDATE_ACTIONS,
    allow_menu: bool = False,
    probe_states: int = 4,
    random_steps: int = 150,
    seed: int = 0,
) -> list[int]:
    """Drop button combinations this game can't tell apart from a simpler one.

    Compares RAM signatures after a short and a long hold of each combination,
    from several game states (the start state plus states reached by random
    play). Combinations identical in every test collapse to the one with the
    fewest buttons.
    """
    rng = random.Random(seed)
    pool = [b for b in candidates if allow_menu or not (b & MENU_BUTTONS)]
    if 0 not in pool:
        pool.insert(0, 0)
    pool.sort(key=lambda b: (bin(b).count("1"), b))

    signatures: dict[int, list[bytes]] = {b: [] for b in pool}
    for s in range(probe_states):
        env.power_on()
        env.run_buttons(boot_sequence)
        if s > 0:
            for _ in range(random_steps * s):
                env.hold(rng.choice(pool), 4)
        env.save_state()
        for b in pool:
            for frames in (6, PROBE_FRAMES):
                signatures[b].append(_signature(env, b, frames))

    kept: list[int] = []
    seen: set[tuple[bytes, ...]] = set()
    for b in pool:
        sig = tuple(signatures[b])
        if sig in seen:
            continue
        seen.add(sig)
        kept.append(b)
    env.boot(boot_sequence)
    return kept


def probe_positions(
    env: RamNESEnv,
    boot_sequence: Sequence[int],
    actions: Sequence[int],
    num_states: int = 6,
    random_steps: int = 40,
    hold_frames: int = 30,
    max_positions: int = 2,
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Find player-position bytes by counterfactual experiments from several states.

    From each state: hold a button, then release it. A position byte moves
    opposite ways for opposite buttons and stays moved after release
    (velocity bytes decay back; animation bytes don't take sides). Returns
    (addresses best-first, distinct values seen for each, autonomous bytes).
    """
    rng = random.Random(seed)
    moves = [b for b in actions if b != 0]
    votes = np.zeros(len(env.ram), np.float64)
    magnitude = np.zeros(len(env.ram), np.float64)
    autonomous = np.zeros(len(env.ram), bool)
    signatures: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for s in range(num_states):
        env.power_on()
        env.run_buttons(boot_sequence)
        for _ in range(random_steps * s):
            env.hold(rng.choice(list(actions)), 4)
        dm, auto, seen = hold_release(env, moves, hold_frames)
        votes += _movement_bytes(dm)
        magnitude += np.abs(dm).max(0)
        autonomous |= auto
        signatures.append(dm)
        values += seen

    score = votes / num_states
    sig = np.concatenate(signatures)
    distinct = (np.stack(values)[:, :, None] == np.arange(256)).any(0).sum(1)
    order = np.lexsort((-magnitude, -score))
    chosen: list[int] = []
    for addr in order:
        if score[addr] < 0.65 or len(chosen) >= max_positions:
            break
        v = sig[:, addr]
        if any(abs(np.corrcoef(v, sig[:, c])[0, 1]) > 0.9 for c in chosen if v.std() > 0 and sig[:, c].std() > 0):
            continue
        chosen.append(int(addr))
    env.boot(boot_sequence)
    autonomous[chosen] = False
    return chosen, [int(distinct[a]) for a in chosen], [int(a) for a in np.flatnonzero(autonomous)]


@dataclass
class GameProfile:
    """What the agent learned about a game's controls before training."""

    rom_name: str
    rom_sha1: str
    boot_sequence: list[int]
    actions: list[int]
    controllable_bytes: list[int] = field(default_factory=list)
    position_bytes: list[int] = field(default_factory=list)
    position_distinct: list[int] = field(default_factory=list)
    autonomous_bytes: list[int] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: str | Path) -> GameProfile:
        return cls(**json.loads(Path(path).read_text()))


def rom_sha1(rom: str | Path) -> str:
    return hashlib.sha1(Path(rom).read_bytes()).hexdigest()


def build_profile(game: str | Path, allow_menu: bool = False) -> GameProfile:
    """Boot the game, learn which buttons matter and which bytes they move."""
    rom = resolve_rom(game)
    with RamNESEnv(rom, RamEnvConfig(sticky_prob=0.0)) as env:
        boot = discover_boot(env)
        env.boot(boot)
        actions = prune_actions(env, boot, allow_menu=allow_menu)
        env.boot(boot)
        result = probe(env, actions)
        mask = result.controllable_mask()
        positions, distinct, autonomous = probe_positions(env, boot, actions)
    return GameProfile(
        rom_name=rom.name,
        rom_sha1=rom_sha1(rom),
        boot_sequence=boot,
        actions=actions,
        controllable_bytes=[int(i) for i in np.flatnonzero(mask)],
        position_bytes=positions,
        position_distinct=distinct,
        autonomous_bytes=autonomous,
    )


def load_or_build_profile(game: str | Path, path: str | Path, allow_menu: bool = False) -> GameProfile:
    rom = resolve_rom(game)
    p = Path(path)
    if p.exists():
        profile = GameProfile.load(p)
        if profile.rom_sha1 == rom_sha1(rom):
            return profile
    profile = build_profile(rom, allow_menu=allow_menu)
    profile.save(p)
    return profile
