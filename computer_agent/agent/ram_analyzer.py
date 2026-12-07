"""Online analysis of NES work RAM while the agent plays.

Works out, with no game-specific knowledge:

* position bytes  — found by save-state experiments (see ram_probe): bytes that
                    move opposite ways for opposite buttons and stay moved. Their
                    wrap-around carries, watched online, reveal the high byte of a
                    16-bit position (e.g. the level "page").
* objective bytes — bytes that count up and essentially never count down, except
                    a digit or byte rolling over while its neighbour carries
                    (score digits, level number, progress). Adjacent bytes are
                    compared lexicographically, as in tom7's Learnfun/Playfun.
* lives byte      — a small counter that drops by exactly one and stays dropped,
                    close to a burst of RAM changes (the level reloading) or a
                    jump of the player position (respawn).
* clock bytes     — bytes that tick at a fixed rhythm regardless of input;
                    excluded from everything above and from curiosity input.

Those become a reward (objective up, life lost) and an exploration cell
(position + context bytes) used for novelty and Go-Explore.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from computer_agent.environment.ram_env import RAM_SIZE

_CHANGE_RING = 64
_RAM_RING = 64
_SPIKE_WINDOW = 3
_DEATH_WINDOW = 30  # agent steps either side of a lives drop to look for a respawn
_TELEPORT = 32  # a position change this big in one step is a respawn, not movement
_MAX_JUMP_SHARE = 0.1  # real positions jump on ~2% of moves (respawns); scratch bytes ~20%
_MIN_MOVES = 200  # moves seen before a position byte can be judged
_MAX_GROUP = 6
STACK_PAGE = slice(0x100, 0x200)  # 6502 hardware stack: return addresses, never game state


@dataclass
class RewardWeights:
    objective: float = 1.0
    life_loss: float = 1.0
    new_cell: float = 0.05


def signed_delta(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Byte change as a signed value in [-128, 127] (wrap-around aware)."""
    return ((cur.astype(np.int16) - prev.astype(np.int16) + 128) % 256) - 128


class RamAnalyzer:
    """Accumulates RAM statistics and periodically re-derives the game model."""

    def __init__(
        self,
        max_envs: int = 64,
        quant: int = 16,
        refresh_every: int = 2000,
        freeze_after: int = 100_000,
        live_warmup: int = 2000,
    ) -> None:
        self.max_envs = max_envs
        self.quant = quant
        self.refresh_every = refresh_every
        self.freeze_after = freeze_after
        self.live_warmup = live_warmup

        self.n_obs = 0
        self.n_obs_live = 0
        self.changed_total = 0
        self.change = np.zeros(RAM_SIZE, np.int64)
        self.inc = np.zeros(RAM_SIZE, np.int64)
        self.dec = np.zeros(RAM_SIZE, np.int64)
        self.dec_true = np.zeros(RAM_SIZE, np.int64)
        self.inc_calm = np.zeros(RAM_SIZE, np.int64)
        self.seen = np.zeros((RAM_SIZE, 256), bool)
        self.iv_n = np.zeros(RAM_SIZE, np.float64)
        self.iv_sum = np.zeros(RAM_SIZE, np.float64)
        self.iv_sq = np.zeros(RAM_SIZE, np.float64)
        self.dec_events = np.zeros(RAM_SIZE, np.int64)
        self.dec_confirmed = np.zeros(RAM_SIZE, np.int64)
        # Values each byte held right before a confirmed drop. A lives counter counts down
        # through several (3 -> 2 -> 1 -> 0); a status flag only ever drops 1 -> 0.
        self.dec_from = np.zeros((RAM_SIZE, 256), bool)
        self.move_n = np.zeros(RAM_SIZE, np.int64)
        # Calm increases seen once episodes end at a death. Before the lives byte is known,
        # play can run past game over into the attract-mode demo, whose counters look like
        # progress; a byte must keep rising afterwards to anchor an objective.
        self.inc_live = np.zeros(RAM_SIZE, np.int64)
        self.jump_n = np.zeros(RAM_SIZE, np.int64)
        self.carry_hits: dict[int, np.ndarray] = {}
        self.wrap_n: dict[int, int] = {}

        self._last_change = np.full((max_envs, RAM_SIZE), -1, np.int64)
        self._env_t = np.zeros(max_envs, np.int64)
        self._chg_ring = np.zeros((max_envs, _CHANGE_RING), np.int32)
        self._ram_ring = np.zeros((max_envs, _RAM_RING, RAM_SIZE), np.uint8)
        self._pending: list[tuple[int, int, int]] = []
        self._lives_watch = np.zeros(RAM_SIZE, bool)
        self._since_refresh = 0

        self.clock = np.zeros(RAM_SIZE, bool)
        self.autonomous = np.zeros(RAM_SIZE, bool)
        self.position_bytes: list[int] = []
        self.position_quant: list[int] = []
        self.context_bytes: list[int] = []
        self.objective_groups: list[list[int]] = []
        self.lives_byte: int | None = None
        self.cells_frozen = False
        self.cell_version = 0

    # ── Inputs ─────────────────────────────────────────────────────────────

    def set_positions(self, addrs: Sequence[int], distinct_values: Sequence[int] | None = None) -> None:
        """Use the position bytes found by save-state probing."""
        addrs = [int(a) for a in addrs]
        distinct = list(distinct_values) if distinct_values is not None else [256] * len(addrs)
        quant = [self.quant if dv > 32 else 1 for dv in distinct]
        if (addrs, quant) != (self.position_bytes, self.position_quant):
            self.position_bytes, self.position_quant = addrs, quant
            self.context_bytes = []
            self.cell_version += 1

    def set_autonomous(self, addrs: Sequence[int]) -> None:
        """Bytes probing showed change identically whatever the player does (music, timers)."""
        self.autonomous[:] = False
        self.autonomous[list(addrs)] = True

    def observe(self, prev: np.ndarray, cur: np.ndarray, env_ids: Sequence[int] | np.ndarray | None = None) -> None:
        """Record a batch of in-episode transitions: prev/cur are (N, 2048) uint8."""
        prev = np.atleast_2d(np.asarray(prev, np.uint8))
        cur = np.atleast_2d(np.asarray(cur, np.uint8))
        n = prev.shape[0]
        env_ids = np.arange(n) if env_ids is None else np.asarray(env_ids, np.int64)

        p16 = prev.astype(np.int16)
        c16 = cur.astype(np.int16)
        d = signed_delta(prev, cur)
        changed = d != 0
        n_changed = changed.sum(1)
        self.move_n += changed.sum(0)
        self.jump_n += (np.abs(d) >= _TELEPORT).sum(0)
        mean_changed = (self.changed_total + int(n_changed.sum())) / (self.n_obs + n)
        spike_rows = n_changed >= max(100.0, 4.0 * mean_changed)

        self.n_obs += n
        self.changed_total += int(n_changed.sum())
        self.change += changed.sum(0)
        self.inc += (d > 0).sum(0)
        self.dec += (d < 0).sum(0)
        self.seen[np.broadcast_to(np.arange(RAM_SIZE), cur.shape), cur] = True

        # A drop only counts as a carry when it rolled over and a neighbouring byte went up
        # in the same step (or rolled over itself, as in 99 -> 100).
        up = d > 0
        roll = ((p16 >= 192) & (c16 < 64)) | (((p16 & 0x0F) == 9) & ((c16 & 0x0F) == 0))
        carry = np.zeros_like(up)
        for _ in range(_MAX_GROUP):
            source = up | carry
            neighbour = np.zeros_like(up)
            neighbour[:, 1:] |= source[:, :-1]
            neighbour[:, :-1] |= source[:, 1:]
            nxt = roll & neighbour
            if np.array_equal(nxt, carry):
                break
            carry = nxt
        true_drop = (d < 0) & ~carry & ~spike_rows[:, None]
        self.dec_true += true_drop.sum(0)
        self.inc_calm += (up & ~spike_rows[:, None]).sum(0)
        if self.lives_byte is not None:
            self.inc_live += (up & ~spike_rows[:, None]).sum(0)
            self.n_obs_live += n

        dec1 = (c16 == (p16 - 1) % 256) & ((p16 <= 99) | (p16 == 0)) & self._lives_watch
        w = np.asarray(self.position_bytes, np.int64)
        for i in range(n):
            e = int(env_ids[i])
            t = int(self._env_t[e]) + 1
            self._env_t[e] = t
            idx = np.flatnonzero(changed[i])
            last = self._last_change[e, idx]
            ok = last >= 0
            iv = (t - last[ok]).astype(np.float64)
            self.iv_n[idx[ok]] += 1
            self.iv_sum[idx[ok]] += iv
            self.iv_sq[idx[ok]] += iv * iv
            self._last_change[e, idx] = t
            self._chg_ring[e, t % _CHANGE_RING] = n_changed[i]
            self._ram_ring[e, t % _RAM_RING] = cur[i]
            for addr in np.flatnonzero(dec1[i]):
                self._pending.append((e, t, int(addr)))
            if len(w):
                pw, cw = p16[i, w], c16[i, w]
                wrapped = w[((pw >= 192) & (cw < 64)) | ((pw < 64) & (cw >= 192))]
                if len(wrapped):
                    step1 = (np.abs(d[i]) == 1).astype(np.int32)
                    for addr in wrapped:
                        a = int(addr)
                        self.carry_hits.setdefault(a, np.zeros(RAM_SIZE, np.int32))
                        self.carry_hits[a] += step1
                        self.wrap_n[a] = self.wrap_n.get(a, 0) + 1

        self._resolve_pending()
        self._since_refresh += n
        if self._since_refresh >= self.refresh_every:
            self.refresh()

    def _resolve_pending(self) -> None:
        if not self._pending:
            return
        mean_changed = self.changed_total / max(self.n_obs, 1)
        threshold = max(100.0, 4.0 * mean_changed)
        keep: list[tuple[int, int, int]] = []
        pos = self.position_bytes
        for e, t, addr in self._pending:
            now = int(self._env_t[e])
            if now < t + _DEATH_WINDOW:
                keep.append((e, t, addr))
                continue
            if now - (t - _DEATH_WINDOW) >= _RAM_RING:
                continue  # window already overwritten; drop the evidence
            spike = max(self._chg_ring[e, s % _CHANGE_RING]
                        for s in range(t - _SPIKE_WINDOW, t + _SPIKE_WINDOW + 1)) >= threshold
            teleport = False
            if pos:
                steps = [s % _RAM_RING for s in range(t - _DEATH_WINDOW, t + _DEATH_WINDOW + 1)]
                track = self._ram_ring[e][steps][:, pos]
                teleport = bool((np.abs(signed_delta(track[:-1], track[1:])) >= _TELEPORT).any())
            ring = self._ram_ring[e, :, addr]
            # A counter holds its value before and after the drop; a blip flips straight back.
            persisted = (ring[now % _RAM_RING] == ring[t % _RAM_RING]
                         and ring[(t - 1) % _RAM_RING] == ring[(t - 1 - _SPIKE_WINDOW) % _RAM_RING])
            self.dec_events[addr] += 1
            if (spike or teleport) and persisted:
                self.dec_confirmed[addr] += 1
                self.dec_from[addr, ring[(t - 1) % _RAM_RING]] = True
        self._pending = keep

    # ── Model derivation ───────────────────────────────────────────────────

    def refresh(self) -> None:
        """Re-derive clocks, lives, context and objectives from the statistics."""
        self._since_refresh = 0
        n = max(self.n_obs, 1)
        freq = self.change / n
        distinct = self.seen.sum(1)

        mean_iv = np.divide(self.iv_sum, self.iv_n, out=np.zeros(RAM_SIZE), where=self.iv_n > 0)
        var_iv = np.divide(self.iv_sq, self.iv_n, out=np.zeros(RAM_SIZE), where=self.iv_n > 0) - mean_iv**2
        # Fast, metronome-regular bytes are clocks. Slow regular ones may be steady progress;
        # input-independent slow counters are caught by save-state probing instead.
        self.clock = (self.iv_n >= 8) & (np.sqrt(np.maximum(var_iv, 0)) < 0.15 * mean_iv) & (freq >= 0.05)

        self._lives_watch = (freq < 0.01) & ~self.seen[:, 100:255].any(1) & ~self.clock
        self._lives_watch[STACK_PAGE] = False

        ratio = np.divide(self.dec_confirmed, self.dec_events, out=np.zeros(RAM_SIZE), where=self.dec_events > 0)
        lives_ok = ((self.dec_confirmed >= 2) & (ratio >= 0.6) & (distinct >= 3) & (self.inc < self.dec)
                    & (self.dec_from.sum(1) >= 2))
        if lives_ok.any():
            self.lives_byte = int(np.argmax(np.where(lives_ok, self.dec_confirmed * ratio, -np.inf)))

        if not self.cells_frozen:
            self._drop_jumpy_positions()
            self._refresh_context()
        self._refresh_objectives(freq)

        if not self.cells_frozen and self.position_bytes and self.n_obs >= self.freeze_after:
            self.cells_frozen = True

    def _drop_jumpy_positions(self) -> None:
        """Drop probed position bytes that jump too often to be a real position.

        Probing can pick a scratch byte that follows the player for a moment but is
        rewritten with unrelated values most frames; its jumps would look like
        respawns and fill the cell archive with noise.
        """
        keep = [i for i, a in enumerate(self.position_bytes)
                if self.move_n[a] < _MIN_MOVES or self.jump_n[a] <= _MAX_JUMP_SHARE * self.move_n[a]]
        if len(keep) != len(self.position_bytes):
            self.position_bytes = [self.position_bytes[i] for i in keep]
            self.position_quant = [self.position_quant[i] for i in keep]
            self.context_bytes = []
            self.cell_version += 1

    def _refresh_context(self) -> None:
        if self.n_obs >= 1000 and self.position_bytes:
            distinct = self.seen[self.position_bytes].sum(1)
            quant = [self.quant if dv > 32 else 1 for dv in distinct]
            if quant != self.position_quant:
                self.position_quant = quant
                self.cell_version += 1
        context: list[int] = []
        for p in self.position_bytes:
            hits = self.carry_hits.get(p)
            if hits is None or self.wrap_n.get(p, 0) < 3:
                continue
            r = hits / self.wrap_n[p]
            r[self.position_bytes] = 0
            r[self.clock] = 0
            r[STACK_PAGE] = 0
            best = int(np.argmax(r))
            if r[best] >= 0.6 and best not in context:
                context.append(best)
        if context != self.context_bytes:
            self.context_bytes = context
            self.cell_version += 1

    def _refresh_objectives(self, freq: np.ndarray) -> None:
        eligible = (freq < 0.01) & ~self.clock & ~self.autonomous
        eligible[STACK_PAGE] = False
        for a in self.position_bytes + self.context_bytes:
            eligible[a] = False
        if self.lives_byte is not None:
            eligible[self.lives_byte] = False
        # Progress never falls during play; it may reset at a game over (a reload), but
        # not at every reload like object tables do.
        strong = (eligible & (self.inc_calm >= 3) & (self.dec_true <= 0.02 * self.inc)
                  & (self.dec <= 0.34 * self.inc))
        if self.lives_byte is not None and self.n_obs_live >= self.live_warmup:
            strong &= self.inc_live >= 3
        # Higher digits of a score change rarely; they join a group next to a strong byte
        # as long as they have only ever counted up.
        weak = eligible & (self.inc_calm >= 1) & (self.dec_true == 0)
        member = strong.copy()
        changed = True
        while changed:
            grow = weak & ~member & (np.roll(member, 1) | np.roll(member, -1))
            changed = bool(grow.any())
            member |= grow
        groups: list[list[int]] = []
        for a in np.flatnonzero(member):
            if groups and a == groups[-1][-1] + 1 and len(groups[-1]) < _MAX_GROUP:
                groups[-1].append(int(a))
            else:
                groups.append([int(a)])
        self.objective_groups = [self._orient(g) for g in groups if strong[g].any()]

    def _orient(self, group: list[int]) -> list[int]:
        """Order a byte group most-significant-first."""
        if len(group) == 1 or not self.seen[group, 10:].any():
            return group  # one decimal digit per byte: written left-to-right
        hist = self._ram_ring[:, :, group].astype(np.int64)
        drops_big = int((np.diff(_composite(hist), axis=1) < 0).sum())
        drops_little = int((np.diff(_composite(hist[..., ::-1]), axis=1) < 0).sum())
        return group if drops_big < drops_little else group[::-1]

    # ── Outputs ─────────────────────────────────────────────────────────────

    def objective_delta(self, prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
        """+1 per objective group that went up, -1 per group that went down, clipped."""
        prev = np.atleast_2d(prev)
        cur = np.atleast_2d(cur)
        out = np.zeros(prev.shape[0], np.float32)
        for g in self.objective_groups:
            out += np.sign(_composite(cur[:, g].astype(np.int64)) - _composite(prev[:, g].astype(np.int64)))
        return np.clip(out, -1.0, 1.0)

    def objective_value(self, ram: np.ndarray) -> np.ndarray:
        """Monotone progress score of RAM rows: digits of all objective groups combined."""
        ram = np.atleast_2d(ram)
        total = np.zeros(ram.shape[0], np.float64)
        for g in self.objective_groups:
            total += np.log1p(_composite(ram[:, g].astype(np.int64)).astype(np.float64))
        return total

    def life_lost(self, prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
        prev = np.atleast_2d(prev)
        cur = np.atleast_2d(cur)
        if self.lives_byte is None:
            return np.zeros(prev.shape[0], bool)
        p = prev[:, self.lives_byte].astype(np.int16)
        c = cur[:, self.lives_byte].astype(np.int16)
        return c == (p - 1) % 256

    def cells(self, rams: np.ndarray) -> list[bytes]:
        """Exploration cell keys: exact context bytes + quantized position bytes."""
        rams = np.atleast_2d(rams)
        parts = [rams[:, self.context_bytes]]
        if self.position_bytes:
            parts.append(rams[:, self.position_bytes] // np.asarray(self.position_quant, np.uint8))
        keys = np.concatenate(parts, axis=1).astype(np.uint8)
        return [row.tobytes() for row in keys]

    def rnd_mask(self) -> np.ndarray:
        """Bytes worth feeding to curiosity: drop the stack, clocks and constant churn."""
        mask = np.ones(RAM_SIZE, bool)
        mask[STACK_PAGE] = False
        if self.n_obs >= 1000:
            freq = self.change / self.n_obs
            mask &= ~self.clock & (freq < 0.95)
        mask &= ~self.autonomous
        mask[self.position_bytes] = True
        return mask

    def describe(self) -> dict:
        return {
            "observations": int(self.n_obs),
            "position_bytes": [f"0x{a:03X}" for a in self.position_bytes],
            "context_bytes": [f"0x{a:03X}" for a in self.context_bytes],
            "objective_groups": [[f"0x{a:03X}" for a in g] for g in self.objective_groups],
            "lives_byte": None if self.lives_byte is None else f"0x{self.lives_byte:03X}",
            "clock_bytes": int(self.clock.sum()),
            "cells_frozen": self.cells_frozen,
        }

    # ── Persistence ─────────────────────────────────────────────────────────

    _ARRAYS = ("change", "inc", "dec", "dec_true", "inc_calm", "seen", "iv_n", "iv_sum", "iv_sq",
               "dec_events", "dec_confirmed", "dec_from", "move_n", "jump_n", "inc_live", "clock", "autonomous")
    _META = ("n_obs", "n_obs_live", "changed_total", "position_bytes", "position_quant", "context_bytes",
             "objective_groups", "lives_byte", "cells_frozen", "cell_version")

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in self._ARRAYS}
        keys = list(self.carry_hits)
        arrays["carry_keys"] = np.array(keys, np.int64)
        arrays["carry_vals"] = np.stack([self.carry_hits[k] for k in keys]) if keys else np.zeros((0, RAM_SIZE), np.int32)
        arrays["wrap_n"] = np.array([self.wrap_n[k] for k in keys], np.int64)
        np.savez_compressed(d / "analyzer.npz", **arrays)
        (d / "analyzer.json").write_text(json.dumps({k: getattr(self, k) for k in self._META}, indent=2))

    def load(self, directory: str | Path) -> bool:
        d = Path(directory)
        if not (d / "analyzer.json").exists() or not (d / "analyzer.npz").exists():
            return False
        meta = json.loads((d / "analyzer.json").read_text())
        with np.load(d / "analyzer.npz") as z:
            # A save from an older analyzer version lacks newer statistics: re-learn instead.
            needed = set(self._ARRAYS) | {"carry_keys", "carry_vals", "wrap_n"}
            if not needed <= set(z.files) or not set(self._META) <= set(meta):
                return False
            for k in self._ARRAYS:
                setattr(self, k, z[k].copy())
            self.carry_hits = {int(k): v.copy() for k, v in zip(z["carry_keys"], z["carry_vals"])}
            self.wrap_n = {int(k): int(n) for k, n in zip(z["carry_keys"], z["wrap_n"])}
        for k in self._META:
            setattr(self, k, meta[k])
        freq = self.change / max(self.n_obs, 1)
        self._lives_watch = (freq < 0.01) & ~self.seen[:, 100:255].any(1) & ~self.clock
        self._lives_watch[STACK_PAGE] = False
        return True


def _composite(values: np.ndarray) -> np.ndarray:
    """Combine byte columns (most significant first, last axis) into one integer."""
    out = np.zeros(values.shape[:-1], np.int64)
    for i in range(values.shape[-1]):
        out = out * 256 + values[..., i]
    return out


class EpisodeTracker:
    """Per-env episode bookkeeping: shaped reward, life-loss terminals, stall detection."""

    def __init__(
        self,
        analyzer: RamAnalyzer,
        num_envs: int,
        weights: RewardWeights | None = None,
        stall_steps: int = 400,
    ) -> None:
        self.analyzer = analyzer
        self.weights = weights or RewardWeights()
        self.stall_steps = stall_steps
        self._cells: list[set[bytes]] = [set() for _ in range(num_envs)]
        self._since_new = np.zeros(num_envs, np.int64)
        self._version = analyzer.cell_version
        # Episodes begun before the lives byte was known: nothing ended them at a death,
        # so they may be past game over (attract mode). They restart once it is known.
        self._blind = np.zeros(num_envs, bool)

    def start(self, env_idx: int, ram: np.ndarray) -> None:
        self._cells[env_idx] = set(self.analyzer.cells(ram))
        self._since_new[env_idx] = 0
        self._blind[env_idx] = self.analyzer.lives_byte is None

    def step(self, prev: np.ndarray, cur: np.ndarray) -> dict:
        a = self.analyzer
        objective = a.objective_delta(prev, cur)
        life_lost = a.life_lost(prev, cur)
        cells = a.cells(cur)
        if a.cell_version != self._version:
            # Cell definition changed: restart novelty bookkeeping without a reward burst.
            self._version = a.cell_version
            self._cells = [{c} for c in cells]
            self._since_new[:] = 0
        new_cell = np.zeros(len(cells), bool)
        for i, c in enumerate(cells):
            if c not in self._cells[i]:
                self._cells[i].add(c)
                new_cell[i] = True
        self._since_new = np.where(new_cell, 0, self._since_new + 1)
        w = self.weights
        reward = w.objective * objective - w.life_loss * life_lost + w.new_cell * new_cell
        return {
            "reward": reward.astype(np.float32),
            "objective": objective,
            "life_lost": life_lost,
            "stalled": (self._since_new >= self.stall_steps) | (self._blind & (a.lives_byte is not None)),
            "new_cell": new_cell,
            "cells": cells,
        }
