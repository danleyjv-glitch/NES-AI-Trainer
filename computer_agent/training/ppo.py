"""PPO + RND + Go-Explore trainer for any natively emulated NES game.

Per game, the trainer keeps a folder (training_output/nes/<game>/) holding:
  profile.json     boot sequence, pruned action set, probed position bytes
  analyzer/        RAM statistics and the discovered game model
  archive.pkl      Go-Explore cells with their best trajectories
  latest.pt        policy, curiosity model, optimizer, normalizers
  best.pt          policy with the best recent episode progress
  metrics.csv      one row per update; tb/ has the same in TensorBoard
Running again resumes all of it, so the agent keeps improving across runs.

PPO details follow Huang et al., "The 37 Implementation Details of PPO"
(parallel envs, fixed-length rollouts, GAE, several epochs of minibatch
updates, per-minibatch advantage normalisation, LR annealing, orthogonal
init, gradient clipping). Curiosity follows Burda et al. 2018 (RND, separate
non-episodic intrinsic value head, intrinsic reward normalised by the running
std of its discounted return).
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from computer_agent.agent.ram_analyzer import EpisodeTracker, RamAnalyzer, RewardWeights
from computer_agent.agent.ram_policy import RND, ActorCritic, PolicyConfig, RunningMeanStd, entropy_and_logprob
from computer_agent.agent.ram_probe import GameProfile, load_or_build_profile
from computer_agent.environment.ram_env import RamEnvConfig, resolve_rom
from computer_agent.environment.vec_env import SyncVecRamEnv, VecRamEnv
from computer_agent.training.demos import Demo, bc_pretrain, learn_from_demo, replay_demo, seed_archive
from computer_agent.training.go_explore import CellArchive


@dataclass
class TrainConfig:
    game: str
    out_dir: str = "training_output/nes"
    num_envs: int = 8
    rollout_len: int = 128
    epochs: int = 4
    minibatches: int = 4
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma_ext: float = 0.99
    gamma_int: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.1
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ext_coef: float = 2.0
    int_coef: float = 1.0
    use_rnd: bool = True
    use_pixels: bool = False
    frame_stack: int = 4
    frame_skip: int = 4
    sticky_prob: float = 0.25
    max_episode_steps: int = 4500
    stall_steps: int = 400
    go_explore_prob: float = 0.5
    max_return_steps: int = 2000
    weights: RewardWeights = field(default_factory=RewardWeights)
    total_steps: int = 1_000_000
    save_every: int = 10
    seed: int = 0
    parallel: bool = True
    allow_menu: bool = False
    bc_epochs: int = 10


def game_slug(game: str) -> str:
    name = resolve_rom(game).stem
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class NESTrainer:
    """Learns to play one NES game from its RAM. Resumable; call train() repeatedly."""

    def __init__(self, config: TrainConfig, log: Callable[[str], None] | None = None) -> None:
        self.cfg = config
        self.log = log or print
        seed_everything(config.seed)
        torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) // 2)))

        self.rom = resolve_rom(config.game)
        self.dir = Path(config.out_dir) / game_slug(config.game)
        self.dir.mkdir(parents=True, exist_ok=True)

        self.log(f"Learning controls for {self.rom.name} (cached after the first run)...")
        self.profile: GameProfile = load_or_build_profile(self.rom, self.dir / "profile.json", config.allow_menu)
        self.num_actions = len(self.profile.actions)

        self.analyzer = RamAnalyzer(max_envs=max(64, config.num_envs))
        if not self.analyzer.load(self.dir / "analyzer"):
            self.analyzer.set_positions(self.profile.position_bytes, self.profile.position_distinct)
            self.analyzer.set_autonomous(self.profile.autonomous_bytes)
        self.archive = CellArchive(max_trajectory=config.max_return_steps, seed=config.seed)
        self.archive.load(self.dir / "archive.pkl")

        self.model = ActorCritic(PolicyConfig(self.num_actions, config.use_pixels, config.frame_stack))
        self.rnd = RND()
        self.int_rms = RunningMeanStd()
        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(self.rnd.predictor.parameters()), lr=config.lr, eps=1e-5
        )
        self.stats: dict = {"global_step": 0, "updates": 0, "episodes": 0, "best_progress": float("-inf"),
                            "best_recent_objective": float("-inf"), "archive_version": self.analyzer.cell_version}
        self._load_checkpoint()

        self.latest_screen: np.ndarray | None = None
        self.last_metrics: dict = {}
        self.stop_requested = False
        self._recent: deque[dict] = deque(maxlen=50)
        self._writer = None

    # ── Persistence ─────────────────────────────────────────────────────────

    def _load_checkpoint(self) -> None:
        path = self.dir / "latest.pt"
        if not path.exists():
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        if cfg["num_actions"] != self.num_actions or cfg["use_pixels"] != self.cfg.use_pixels:
            backup = self._backup_models()
            self.log(f"Saved model doesn't match this setup (actions {cfg['num_actions']} vs {self.num_actions}, "
                     f"pixels {cfg['use_pixels']} vs {self.cfg.use_pixels}); starting a fresh policy. "
                     f"The old model was moved to {backup}.")
            return
        self.model.load_state_dict(ckpt["state_dict"])
        self.rnd.load_state_dict(ckpt["rnd"])
        self.int_rms.load_state_dict(ckpt["int_rms"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.stats.update(ckpt.get("stats", {}))
        self.log(f"Resumed: {self.stats['global_step']:,} steps, {self.stats['episodes']:,} episodes so far.")

    def _backup_models(self) -> Path:
        """Move the saved policy files aside so a fresh run can't overwrite them."""
        backup = self.dir / time.strftime("backup_%Y%m%d_%H%M%S")
        backup.mkdir(parents=True, exist_ok=True)
        for name in ("latest.pt", "best.pt", "stats.json", "metrics.csv"):
            if (self.dir / name).exists():
                shutil.move(str(self.dir / name), str(backup / name))
        return backup

    def save(self, best: bool = False) -> None:
        extra = {"rnd": self.rnd.state_dict(), "int_rms": self.int_rms.state_dict(),
                 "optimizer": self.optimizer.state_dict(), "stats": self.stats,
                 "actions": self.profile.actions, "rom": self.rom.name}
        self.model.save(str(self.dir / "latest.pt"), extra)
        if best:
            self.model.save(str(self.dir / "best.pt"), {"stats": self.stats, "actions": self.profile.actions,
                                                       "rom": self.rom.name})
        self.analyzer.save(self.dir / "analyzer")
        self.archive.save(self.dir / "archive.pkl")
        (self.dir / "stats.json").write_text(json.dumps(
            {**self.stats, "analyzer": self.analyzer.describe(), "archive_cells": len(self.archive),
             "config": {k: v for k, v in asdict(self.cfg).items() if k != "weights"}}, indent=2, default=str))

    # ── Demonstrations ─────────────────────────────────────────────────────

    @property
    def demo_dir(self) -> Path:
        return self.dir / "demos"

    def ingest_demos(self) -> int:
        """Learn from demo files not seen before: objectives, return points, imitation."""
        used = set(self.stats.get("demos_used", []))
        new: list[tuple[str, Demo]] = []
        for path in sorted(self.demo_dir.glob("*.json")) if self.demo_dir.exists() else []:
            if path.name in used:
                continue
            demo = Demo.load(path)
            if demo.rom_sha1 != self.profile.rom_sha1 or demo.boot_sequence != self.profile.boot_sequence:
                self.log(f"Skipping demo {path.name}: recorded for a different ROM or start point.")
                continue
            new.append((path.name, demo))
        if not new:
            return 0
        rollouts = [replay_demo(self.rom, d, pixels=self.cfg.use_pixels) for _, d in new]
        for r in rollouts:
            learn_from_demo(self.analyzer, r)
        self._sync_archive_version()
        stored = sum(seed_archive(self.archive, self.analyzer, r) for r in rollouts)
        if self.cfg.bc_epochs > 0:
            acc = bc_pretrain(self.model, rollouts, self.profile.actions, epochs=self.cfg.bc_epochs)
            self.log(f"Imitation pretraining on {sum(len(r.buttons) for r in rollouts):,} demo steps: "
                     f"accuracy {acc[-1]:.0%}")
        self.stats["demos_used"] = sorted(used | {name for name, _ in new})
        self.log(f"Learned from {len(new)} demo(s): {stored} return points, analyzer: {self.analyzer.describe()}")
        self.save()
        return len(new)

    # ── Environment helpers ────────────────────────────────────────────────

    def _make_env(self) -> VecRamEnv | SyncVecRamEnv:
        c = self.cfg
        env_cfg = RamEnvConfig(frame_skip=c.frame_skip, sticky_prob=c.sticky_prob, pixels=c.use_pixels,
                               max_episode_steps=c.max_episode_steps)
        cls = VecRamEnv if c.parallel and c.num_envs > 1 else SyncVecRamEnv
        return cls(self.rom, c.num_envs, env_cfg, self.profile.actions, self.profile.boot_sequence, seed=c.seed)

    def _choose_start(self) -> bytes:
        if self.archive and random.random() < self.cfg.go_explore_prob:
            picked = self.archive.select()
            if picked is not None:
                return picked[1]
        return b""

    def _sync_archive_version(self) -> None:
        if self.analyzer.cell_version != self.stats["archive_version"]:
            self.archive.clear()
            self.stats["archive_version"] = self.analyzer.cell_version

    # ── Training ───────────────────────────────────────────────────────────

    def train(
        self,
        total_steps: int | None = None,
        on_update: Callable[[dict], None] | None = None,
    ) -> list[dict]:
        c = self.cfg
        total = total_steps or c.total_steps
        n, t_len = c.num_envs, c.rollout_len
        num_updates = max(1, total // (n * t_len))
        self.ingest_demos()
        tracker = EpisodeTracker(self.analyzer, n, c.weights, c.stall_steps)
        history: list[dict] = []

        env = self._make_env()
        try:
            starts = [self._choose_start() for _ in range(n)]
            s = env.reset(list(starts))
            ram = s.ram.copy()
            prev_ram = ram.copy()
            frames = self._init_frames(s.frames)
            traj = [bytearray(st) for st in starts]
            ep = [self._new_episode_stats(ram[i]) for i in range(n)]
            for i in range(n):
                tracker.start(i, ram[i])
            if self.rnd.obs_rms.count < 1:
                self.rnd.update_obs_stats(torch.from_numpy(ram))

            for update in range(num_updates):
                if self.stop_requested:
                    break
                if c.anneal_lr:
                    for g in self.optimizer.param_groups:
                        g["lr"] = c.lr * (1.0 - update / num_updates)
                self.rnd.set_mask(torch.from_numpy(self.analyzer.rnd_mask()))
                self._sync_archive_version()
                t0 = time.time()

                buf_ram = np.zeros((t_len, n, ram.shape[1]), np.uint8)
                buf_prev = np.zeros_like(buf_ram)
                buf_next = np.zeros_like(buf_ram)
                buf_frames = np.zeros((t_len, n, *frames.shape[1:]), np.uint8) if frames is not None else None
                buf_act = np.zeros((t_len, n), np.int64)
                buf_logp = np.zeros((t_len, n), np.float32)
                buf_vext = np.zeros((t_len, n), np.float32)
                buf_vint = np.zeros((t_len, n), np.float32)
                buf_rext = np.zeros((t_len, n), np.float32)
                buf_done = np.zeros((t_len, n), np.float32)
                finished: list[dict] = []

                for t in range(t_len):
                    buf_ram[t], buf_prev[t] = ram, prev_ram
                    if buf_frames is not None:
                        buf_frames[t] = frames
                    with torch.no_grad():
                        logits, v_ext, v_int = self.model(
                            torch.from_numpy(ram), torch.from_numpy(prev_ram),
                            None if frames is None else torch.from_numpy(frames))
                        dist = torch.distributions.Categorical(logits=logits)
                        action = dist.sample()
                    buf_act[t] = action.numpy()
                    buf_logp[t] = dist.log_prob(action).numpy()
                    buf_vext[t], buf_vint[t] = v_ext.numpy(), v_int.numpy()

                    s = env.step(buf_act[t])
                    if s.screen is not None:
                        self.latest_screen = s.screen
                    new_ram = s.ram
                    self.analyzer.observe(ram, new_ram, np.arange(n))
                    fb = tracker.step(ram, new_ram)
                    buf_next[t] = new_ram
                    buf_rext[t] = fb["reward"]
                    scores = self.analyzer.objective_value(new_ram)
                    done = fb["life_lost"] | fb["stalled"] | s.truncated
                    buf_done[t] = done

                    for i in range(n):
                        traj[i].append(int(s.buttons[i]))
                        e = ep[i]
                        e["return"] += float(fb["reward"][i])
                        e["objective"] += float(fb["objective"][i])
                        e["length"] += 1
                        e["progress"] = max(e["progress"], float(scores[i]))
                        if fb["new_cell"][i]:
                            e["cells"] += 1
                            self.archive.update(fb["cells"][i], traj[i], float(scores[i]))

                    next_frames = self._push_frames(frames, s.frames)
                    resets: dict[int, bytes] = {}
                    for i in np.flatnonzero(done):
                        reason = "life lost" if fb["life_lost"][i] else ("stalled" if fb["stalled"][i] else "time limit")
                        finished.append({**ep[i], "end": reason})
                        resets[int(i)] = self._choose_start()
                    prev_ram = new_ram.copy()
                    ram = new_ram.copy()
                    if resets:
                        for i, r in env.reset_some(resets).items():
                            ram[i] = prev_ram[i] = r[0]
                            if next_frames is not None:
                                next_frames[i] = r[1][None]
                            traj[i] = bytearray(resets[i])
                            ep[i] = self._new_episode_stats(ram[i])
                            tracker.start(i, ram[i])
                    frames = next_frames

                metrics = self._update(buf_ram, buf_prev, buf_next, buf_frames, buf_act, buf_logp, buf_vext,
                                       buf_vint, buf_rext, buf_done, ram, prev_ram, frames)
                metrics.update(self._record_episodes(finished))
                self.stats["global_step"] += n * t_len
                self.stats["updates"] += 1
                metrics.update({
                    "update": self.stats["updates"],
                    "global_step": self.stats["global_step"],
                    "steps_per_sec": n * t_len / max(time.time() - t0, 1e-6),
                    "archive_cells": len(self.archive),
                    "lr": self.optimizer.param_groups[0]["lr"],
                })
                self._log_metrics(metrics)
                self.last_metrics = metrics
                history.append(metrics)

                improved = (len(self._recent) >= 10
                            and metrics["recent_objective"] > self.stats["best_recent_objective"])
                if improved:
                    self.stats["best_recent_objective"] = metrics["recent_objective"]
                if (update + 1) % c.save_every == 0 or improved:
                    self.save(best=improved)
                if on_update is not None:
                    on_update(metrics)
        finally:
            env.close()
            self.save()
            if self._writer is not None:
                self._writer.flush()
        return history

    def _init_frames(self, first: np.ndarray | None) -> np.ndarray | None:
        if first is None:
            return None
        return np.repeat(first[:, None], self.cfg.frame_stack, axis=1)

    @staticmethod
    def _push_frames(stack: np.ndarray | None, new: np.ndarray | None) -> np.ndarray | None:
        if stack is None or new is None:
            return None
        return np.concatenate([stack[:, 1:], new[:, None]], axis=1)

    def _new_episode_stats(self, ram: np.ndarray) -> dict:
        start = float(self.analyzer.objective_value(ram)[0])
        return {"return": 0.0, "objective": 0.0, "length": 0, "cells": 0, "progress": start}

    # ── PPO update ──────────────────────────────────────────────────────────

    def _gae(self, rewards: np.ndarray, values: np.ndarray, last_value: np.ndarray, dones: np.ndarray,
             gamma: float) -> tuple[np.ndarray, np.ndarray]:
        t_len = rewards.shape[0]
        adv = np.zeros_like(rewards)
        last = np.zeros(rewards.shape[1], np.float32)
        for t in reversed(range(t_len)):
            next_v = last_value if t == t_len - 1 else values[t + 1]
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_v * nonterminal - values[t]
            last = delta + gamma * self.cfg.gae_lambda * nonterminal * last
            adv[t] = last
        return adv, adv + values

    def _intrinsic_rewards(self, next_ram: np.ndarray) -> np.ndarray:
        t_len, n = next_ram.shape[:2]
        flat = torch.from_numpy(next_ram.reshape(t_len * n, -1))
        r = self.rnd.intrinsic_reward(flat).numpy().reshape(t_len, n).astype(np.float32)
        # Normalise by the running std of the discounted intrinsic return (RND paper).
        disc = np.zeros(n, np.float32)
        returns = np.zeros_like(r)
        for t in range(t_len):
            disc = disc * self.cfg.gamma_int + r[t]
            returns[t] = disc
        self.int_rms.update(torch.from_numpy(returns.reshape(-1)))
        return r / float(self.int_rms.std)

    def _update(self, buf_ram, buf_prev, buf_next, buf_frames, buf_act, buf_logp, buf_vext, buf_vint,
                buf_rext, buf_done, last_ram, last_prev, last_frames) -> dict:
        c = self.cfg
        t_len, n = buf_act.shape
        with torch.no_grad():
            _, last_vext, last_vint = self.model(
                torch.from_numpy(last_ram), torch.from_numpy(last_prev),
                None if last_frames is None else torch.from_numpy(last_frames))
        adv_ext, ret_ext = self._gae(buf_rext, buf_vext, last_vext.numpy(), buf_done, c.gamma_ext)
        if c.use_rnd:
            r_int = self._intrinsic_rewards(buf_next)
            adv_int, ret_int = self._gae(r_int, buf_vint, last_vint.numpy(), np.zeros_like(buf_done), c.gamma_int)
        else:
            r_int = np.zeros_like(buf_rext)
            adv_int, ret_int = np.zeros_like(adv_ext), np.zeros_like(adv_ext)
        adv = c.ext_coef * adv_ext + c.int_coef * adv_int

        b = t_len * n
        ram_t = torch.from_numpy(buf_ram.reshape(b, -1))
        prev_t = torch.from_numpy(buf_prev.reshape(b, -1))
        next_t = torch.from_numpy(buf_next.reshape(b, -1))
        frames_t = None if buf_frames is None else torch.from_numpy(buf_frames.reshape(b, *buf_frames.shape[2:]))
        act_t = torch.from_numpy(buf_act.reshape(b))
        logp_t = torch.from_numpy(buf_logp.reshape(b))
        adv_t = torch.from_numpy(adv.reshape(b).astype(np.float32))
        rext_t = torch.from_numpy(ret_ext.reshape(b).astype(np.float32))
        rint_t = torch.from_numpy(ret_int.reshape(b).astype(np.float32))
        if c.use_rnd:
            self.rnd.update_obs_stats(next_t)

        mb_size = max(1, b // c.minibatches)
        clipfracs, kls = [], []
        pg_l = v_l = ent_l = rnd_l = 0.0
        for _ in range(c.epochs):
            perm = torch.randperm(b)
            for start in range(0, b, mb_size):
                idx = perm[start:start + mb_size]
                logits, v_ext, v_int = self.model(ram_t[idx], prev_t[idx], None if frames_t is None else frames_t[idx])
                entropy, new_logp = entropy_and_logprob(logits, act_t[idx])
                log_ratio = new_logp - logp_t[idx]
                ratio = log_ratio.exp()
                mb_adv = adv_t[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - c.clip, 1 + c.clip)).mean()
                v_loss = 0.5 * ((v_ext - rext_t[idx]) ** 2).mean() + 0.5 * ((v_int - rint_t[idx]) ** 2).mean()
                ent = entropy.mean()
                rnd_loss = self.rnd.loss(next_t[idx]) if c.use_rnd else torch.zeros(())
                loss = pg - c.ent_coef * ent + c.vf_coef * v_loss + rnd_loss
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.model.parameters()) + list(self.rnd.predictor.parameters()),
                                         c.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    kls.append(float(((ratio - 1) - log_ratio).mean()))
                    clipfracs.append(float(((ratio - 1).abs() > c.clip).float().mean()))
                pg_l, v_l, ent_l, rnd_l = pg.item(), v_loss.item(), ent.item(), rnd_loss.item()

        var_y = np.var(ret_ext)
        explained = float(1 - np.var(ret_ext - buf_vext) / var_y) if var_y > 0 else 0.0
        return {
            "policy_loss": pg_l, "value_loss": v_l, "entropy": ent_l, "rnd_loss": rnd_l,
            "approx_kl": float(np.mean(kls)), "clipfrac": float(np.mean(clipfracs)),
            "explained_variance": explained, "reward_ext_mean": float(buf_rext.mean()),
            "reward_int_mean": float(r_int.mean()),
        }

    # ── Logging ────────────────────────────────────────────────────────────

    def _record_episodes(self, finished: list[dict]) -> dict:
        for e in finished:
            self._recent.append(e)
            self.stats["episodes"] += 1
            self.stats["best_progress"] = max(self.stats["best_progress"], e["progress"])
        out: dict = {"episodes_finished": len(finished), "best_progress": self.stats["best_progress"]}
        if self._recent:
            out["recent_objective"] = float(np.mean([e["objective"] for e in self._recent]))
            out["recent_return"] = float(np.mean([e["return"] for e in self._recent]))
            out["recent_length"] = float(np.mean([e["length"] for e in self._recent]))
            out["recent_cells"] = float(np.mean([e["cells"] for e in self._recent]))
            out["recent_life_lost"] = float(np.mean([e["end"] == "life lost" for e in self._recent]))
        return out

    def _log_metrics(self, m: dict) -> None:
        path = self.dir / "metrics.csv"
        keys = sorted(m)
        new_file = not path.exists()
        if not new_file:
            with open(path, newline="") as f:
                header = next(csv.reader(f), [])
            if header != keys:
                path.rename(path.with_name(f"metrics_{int(time.time())}.csv"))
                new_file = True
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            if new_file:
                w.writeheader()
            w.writerow(m)
        try:
            if self._writer is None:
                from torch.utils.tensorboard import SummaryWriter
                self._writer = SummaryWriter(str(self.dir / "tb"))
            for k, v in m.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    self._writer.add_scalar(f"nes/{k}", v, m["global_step"])
        except ImportError:
            pass
