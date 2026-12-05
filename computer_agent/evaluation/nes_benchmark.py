"""Multi-game benchmark: trained policy vs. random play, scored the same way.

For each game both agents play with sticky actions (Machado et al. 2018) and
episodes end on a lost life, a stall (no new place for a while) or a step
limit — exactly as in training. Reported per agent:
  goal_events  objective increases minus decreases per episode
  progress     gain in the combined objective value per episode
  new_places   distinct exploration cells reached per episode
  steps        episode length
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from computer_agent.agent.ram_analyzer import EpisodeTracker, RamAnalyzer
from computer_agent.agent.ram_policy import ActorCritic
from computer_agent.agent.ram_probe import load_or_build_profile
from computer_agent.environment.ram_env import RamEnvConfig, RamNESEnv, find_roms, is_native, resolve_rom


@dataclass
class AgentScore:
    game: str
    agent: str
    episodes: int
    goal_events: float
    goal_events_max: float
    progress: float
    new_places: float
    steps: float


def _load_analyzer(gdir: Path, profile, rom, warmup_steps: int, seed: int) -> RamAnalyzer:
    analyzer = RamAnalyzer(max_envs=1)
    if analyzer.load(gdir / "analyzer"):
        return analyzer
    analyzer.set_positions(profile.position_bytes, profile.position_distinct)
    analyzer.set_autonomous(profile.autonomous_bytes)
    env = RamNESEnv(rom, RamEnvConfig(), actions=profile.actions, seed=seed)
    env.boot(profile.boot_sequence)
    rng = np.random.default_rng(seed)
    prev = env.reset().ram
    for t in range(warmup_steps):
        s = env.step(int(rng.integers(len(profile.actions))))
        analyzer.observe(prev[None], s.ram[None])
        prev = s.ram
        if s.truncated or (t + 1) % 1500 == 0:
            prev = env.reset().ram
    env.close()
    analyzer.refresh()
    analyzer.save(gdir / "analyzer")
    return analyzer


def _load_policy(gdir: Path, num_actions: int) -> ActorCritic | None:
    for name in ("best.pt", "latest.pt"):
        if (gdir / name).exists():
            model, _ = ActorCritic.load(str(gdir / name))
            if model.config.num_actions == num_actions and not model.config.use_pixels:
                return model
    return None


def evaluate(
    game: str,
    out_dir: str = "training_output/nes",
    episodes: int = 5,
    max_steps: int = 1500,
    warmup_steps: int = 3000,
    seed: int = 0,
) -> list[AgentScore]:
    from computer_agent.training.ppo import game_slug

    rom = resolve_rom(game)
    gdir = Path(out_dir) / game_slug(game)
    profile = load_or_build_profile(rom, gdir / "profile.json")
    analyzer = _load_analyzer(gdir, profile, rom, warmup_steps, seed)
    agents: dict[str, ActorCritic | None] = {"random": None}
    trained = _load_policy(gdir, len(profile.actions))
    if trained is not None:
        agents["trained"] = trained

    results: list[AgentScore] = []
    for name, model in agents.items():
        env = RamNESEnv(rom, RamEnvConfig(max_episode_steps=max_steps), actions=profile.actions, seed=seed)
        env.boot(profile.boot_sequence)
        rng = np.random.default_rng(seed)
        tracker = EpisodeTracker(analyzer, 1)
        rows = []
        for _ in range(episodes):
            s = env.reset()
            ram = prev = s.ram
            tracker.start(0, ram)
            start_value = float(analyzer.objective_value(ram)[0])
            goals, places, steps = 0.0, 1, 0
            while True:
                if model is None:
                    a = int(rng.integers(len(profile.actions)))
                else:
                    a = int(model.act(torch.from_numpy(ram[None]), torch.from_numpy(prev[None]))[0])
                s = env.step(a)
                fb = tracker.step(ram[None], s.ram[None])
                goals += float(fb["objective"][0])
                places += int(fb["new_cell"][0])
                steps += 1
                prev, ram = ram, s.ram
                if fb["life_lost"][0] or fb["stalled"][0] or s.truncated:
                    break
            rows.append((goals, float(analyzer.objective_value(ram)[0]) - start_value, places, steps))
        env.close()
        arr = np.array(rows, np.float64)
        results.append(AgentScore(rom.stem, name, episodes, float(arr[:, 0].mean()), float(arr[:, 0].max()),
                                  float(arr[:, 1].mean()), float(arr[:, 2].mean()), float(arr[:, 3].mean())))
    return results


def run_benchmark(games: list[str], out_dir: str = "training_output/nes", **kwargs) -> list[AgentScore]:
    scores: list[AgentScore] = []
    for g in games:
        if not is_native(g):
            print(f"skip {g}: mapper not supported by the built-in emulator")
            continue
        t = time.time()
        res = evaluate(g, out_dir=out_dir, **kwargs)
        scores += res
        for r in res:
            print(f"{r.game[:32]:32s} {r.agent:8s} goals {r.goal_events:+6.2f} (max {r.goal_events_max:+.0f})  "
                  f"progress {r.progress:6.2f}  places {r.new_places:6.1f}  steps {r.steps:7.1f}")
        print(f"  ({time.time() - t:.0f}s)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(out / f"benchmark_{stamp}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(scores[0]).keys()) if scores else ["game"])
        w.writeheader()
        for s in scores:
            w.writerow(asdict(s))
    (out / f"benchmark_{stamp}.json").write_text(json.dumps([asdict(s) for s in scores], indent=2))
    return scores


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark NES agents against random play")
    ap.add_argument("games", nargs="*", help="ROM names/paths; default: every native ROM in --folder")
    ap.add_argument("--folder", default="Games")
    ap.add_argument("--out-dir", default="training_output/nes")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=1500)
    args = ap.parse_args(argv)
    games = args.games or [str(p) for p in find_roms(args.folder)]
    run_benchmark(games, out_dir=args.out_dir, episodes=args.episodes, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
