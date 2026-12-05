"""Command line for the RAM-learning NES agent.

    python -m computer_agent.nes_cli games                      list playable ROMs
    python -m computer_agent.nes_cli profile Games/Contra.zip   learn controls + memory layout
    python -m computer_agent.nes_cli train SuperMarioBros --steps 2000000 --watch
    python -m computer_agent.nes_cli watch SuperMarioBros
    python -m computer_agent.nes_cli record SuperMarioBros      play yourself; AI learns from it
    python -m computer_agent.nes_cli benchmark --folder Games
"""

from __future__ import annotations

import argparse
import threading

from computer_agent.environment.ram_env import byte_to_buttons, find_roms, is_native, read_mapper, resolve_rom


def _cmd_games(args: argparse.Namespace) -> None:
    for p in find_roms(args.folder):
        try:
            mapper = read_mapper(resolve_rom(p))
        except (FileNotFoundError, ValueError):
            continue
        status = "built-in (RAM learning)" if is_native(p) else "external emulator only"
        print(f"{p.name:60s} mapper {mapper!s:>3}  {status}")


def _cmd_profile(args: argparse.Namespace) -> None:
    from computer_agent.agent.ram_probe import load_or_build_profile
    from computer_agent.training.ppo import game_slug

    path = f"{args.out_dir}/{game_slug(args.game)}/profile.json"
    p = load_or_build_profile(args.game, path)
    print(f"ROM: {p.rom_name}")
    print(f"Boot: {len(p.boot_sequence)} frames to first control")
    print(f"Actions ({len(p.actions)}): {['+'.join(byte_to_buttons(a)) or 'NOOP' for a in p.actions]}")
    print(f"Position bytes: {[hex(a) for a in p.position_bytes]}")
    print(f"Input-independent bytes ignored: {len(p.autonomous_bytes)}")


def _cmd_train(args: argparse.Namespace) -> None:
    from computer_agent.training.ppo import NESTrainer, TrainConfig

    cfg = TrainConfig(
        game=args.game, out_dir=args.out_dir, num_envs=args.envs, total_steps=args.steps,
        use_pixels=args.pixels, use_rnd=not args.no_rnd, go_explore_prob=args.go_explore,
        lr=args.lr, seed=args.seed,
    )
    trainer = NESTrainer(cfg)

    def report(m: dict) -> None:
        print(f"[{m['global_step']:>9,}] {m['steps_per_sec']:5.0f} steps/s | goals/ep "
              f"{m.get('recent_objective', 0):+.2f} | places/ep {m.get('recent_cells', 0):5.1f} | "
              f"lives lost {m.get('recent_life_lost', 0):4.0%} | cells {m['archive_cells']:,} | "
              f"ent {m['entropy']:.2f} kl {m['approx_kl']:.4f}")

    if not args.watch:
        trainer.train(on_update=report)
        return
    from computer_agent.ram_viewer import watch_training

    stop = threading.Event()
    worker = threading.Thread(target=lambda: trainer.train(on_update=report), daemon=True)
    worker.start()
    watch_training(trainer, stop)
    trainer.stop_requested = True
    worker.join()


def _cmd_watch(args: argparse.Namespace) -> None:
    from computer_agent.ram_viewer import watch_policy

    watch_policy(args.game, out_dir=args.out_dir, greedy=args.greedy, speed=args.speed)


def _cmd_record(args: argparse.Namespace) -> None:
    from computer_agent.ram_viewer import record_demo

    record_demo(args.game, out_dir=args.out_dir)


def _cmd_benchmark(args: argparse.Namespace) -> None:
    from computer_agent.evaluation.nes_benchmark import run_benchmark

    games = args.games or [str(p) for p in find_roms(args.folder)]
    run_benchmark(games, out_dir=args.out_dir, episodes=args.episodes, max_steps=args.max_steps)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nes_cli", description="RAM-learning NES agent")
    ap.add_argument("--out-dir", default="training_output/nes")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("games", help="list ROMs and whether the built-in emulator runs them")
    g.add_argument("--folder", default="Games")
    g.set_defaults(func=_cmd_games)

    p = sub.add_parser("profile", help="learn controls and memory layout")
    p.add_argument("game")
    p.set_defaults(func=_cmd_profile)

    t = sub.add_parser("train", help="train (resumes automatically)")
    t.add_argument("game")
    t.add_argument("--steps", type=int, default=1_000_000)
    t.add_argument("--envs", type=int, default=8)
    t.add_argument("--lr", type=float, default=2.5e-4)
    t.add_argument("--go-explore", type=float, default=0.5, help="chance an episode starts from an archived cell")
    t.add_argument("--pixels", action="store_true", help="also feed 84x84 frames to the policy")
    t.add_argument("--no-rnd", action="store_true", help="disable RND curiosity")
    t.add_argument("--watch", action="store_true", help="show env 1 live while training")
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=_cmd_train)

    w = sub.add_parser("watch", help="watch the trained agent play")
    w.add_argument("game")
    w.add_argument("--greedy", action="store_true")
    w.add_argument("--speed", type=float, default=1.0)
    w.set_defaults(func=_cmd_watch)

    r = sub.add_parser("record", help="play yourself and save a demo")
    r.add_argument("game")
    r.set_defaults(func=_cmd_record)

    b = sub.add_parser("benchmark", help="trained vs random on several games")
    b.add_argument("games", nargs="*")
    b.add_argument("--folder", default="Games")
    b.add_argument("--episodes", type=int, default=5)
    b.add_argument("--max-steps", type=int, default=1500)
    b.set_defaults(func=_cmd_benchmark)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
