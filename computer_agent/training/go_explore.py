"""Go-Explore cell archive (Ecoffet et al., 2019/2021).

Remembers, for every exploration cell the agent has reached, the best known
button trajectory from the start state to it (highest objective score, then
shortest). Episodes can begin by replaying such a trajectory — "first return,
then explore" — so the agent spends its time at the frontier instead of
re-walking the start of the level, and can't permanently forget how to get
somewhere it once reached.

Trajectories are replayed in the emulator, which is fully deterministic, so a
return always lands exactly where it was recorded.
"""

from __future__ import annotations

import math
import pickle
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CellRecord:
    trajectory: bytes  # executed controller byte per agent step, from the start state
    score: float  # objective progress when the cell was reached
    times_seen: int = 0
    times_chosen: int = 0
    times_chosen_since_improved: int = 0

    @property
    def length(self) -> int:
        return len(self.trajectory)


class CellArchive:
    def __init__(self, max_trajectory: int = 6000, seed: int = 0) -> None:
        self.cells: dict[bytes, CellRecord] = {}
        self.max_trajectory = max_trajectory
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.cells)

    def update(self, cell: bytes, trajectory: bytes | bytearray, score: float) -> bool:
        """Record a visit; keep the trajectory if the cell is new or reached better. Returns True if stored."""
        rec = self.cells.get(cell)
        if rec is None:
            if len(trajectory) > self.max_trajectory:
                return False
            self.cells[cell] = CellRecord(bytes(trajectory), score, times_seen=1)
            return True
        rec.times_seen += 1
        better = score > rec.score or (score == rec.score and len(trajectory) < rec.length)
        if better and len(trajectory) <= self.max_trajectory:
            rec.trajectory = bytes(trajectory)
            rec.score = score
            rec.times_chosen_since_improved = 0
            return True
        return False

    def _weight(self, rec: CellRecord) -> float:
        # Count-based weights from the Go-Explore paper: favour rarely chosen,
        # rarely seen cells and ones that recently led to improvements.
        return (
            1.0 / math.sqrt(rec.times_chosen + 1)
            + 1.0 / math.sqrt(rec.times_seen + 1)
            + 1.0 / math.sqrt(rec.times_chosen_since_improved + 1)
        )

    def select(self) -> tuple[bytes, bytes] | None:
        """Pick a cell to return to. Returns (cell, trajectory) or None if empty."""
        if not self.cells:
            return None
        keys = list(self.cells)
        recs = [self.cells[k] for k in keys]
        best = max(r.score for r in recs)
        # Cells at the best objective level get double weight: push the frontier of progress.
        weights = [self._weight(r) * (2.0 if r.score >= best else 1.0) for r in recs]
        key = self._rng.choices(keys, weights=weights, k=1)[0]
        rec = self.cells[key]
        rec.times_chosen += 1
        rec.times_chosen_since_improved += 1
        return key, rec.trajectory

    def best(self) -> CellRecord | None:
        if not self.cells:
            return None
        return max(self.cells.values(), key=lambda r: (r.score, -r.length))

    def clear(self) -> None:
        self.cells.clear()

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"cells": self.cells, "max_trajectory": self.max_trajectory}, f)

    def load(self, path: str | Path) -> bool:
        """Load an archive this program saved earlier (trusted local file)."""
        p = Path(path)
        if not p.exists():
            return False
        with open(p, "rb") as f:
            data = pickle.load(f)
        self.cells = data["cells"]
        self.max_trajectory = data["max_trajectory"]
        return True
