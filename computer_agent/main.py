from __future__ import annotations

import argparse
import sys
from pathlib import Path

from computer_agent.config import AgentConfig, detect_hardware


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="computer-agent",
        description="Autonomous computer control agent",
    )
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run agent on a task")
    run_p.add_argument("task", type=str, help="Task description")
    run_p.add_argument("--model", type=str, default=None, help="Path to model checkpoint")

    record_p = sub.add_parser("record", help="Record a demonstration")
    record_p.add_argument("task", type=str, help="Task description")
    record_p.add_argument("--save-dir", type=str, default="data/demos", help="Save directory")

    train_p = sub.add_parser("train", help="Train on collected demonstrations")
    train_p.add_argument("data_dir", type=str, help="Directory containing demo folders")
    train_p.add_argument("--epochs", type=int, default=10)
    train_p.add_argument("--lr", type=float, default=1e-4)
    train_p.add_argument("--save-dir", type=str, default="training_output")

    eval_p = sub.add_parser("eval", help="Run evaluation benchmark")
    eval_p.add_argument("task", type=str, help="Benchmark task name")

    sub.add_parser("status", help="Show system status")

    return parser


def handle_status() -> None:
    hw = detect_hardware()
    print("=== Computer Agent Status ===")
    print(f"CPU cores:         {hw.get('cpu_count', 'unknown')}")
    print(f"RAM:               {hw.get('ram_gb', 'unknown')} GB")
    print(f"GPU available:     {hw.get('gpu_available', False)}")
    print(f"Screen resolution: {hw.get('screen_resolution', 'unknown')}")

    config = AgentConfig()
    print(f"\nDevice:            {config.device}")
    print(f"Gemini API:        {'configured' if config.gemini_api_key else 'not set'}")
    print(f"Groq API:          {'configured' if config.groq_api_key else 'not set'}")


def handle_run(args: argparse.Namespace) -> None:
    config = AgentConfig()
    if args.model:
        config.model_checkpoint_path = Path(args.model)

    from computer_agent.agent.loop import AgentLoop

    loop = AgentLoop(config)
    loop.register_kill_switch()
    print(f"Running task: {args.task}")
    print("Press Ctrl+Shift+Q to stop the agent")
    results = loop.run(args.task)
    print(f"Completed {len(results)} steps")


def handle_record(args: argparse.Namespace) -> None:
    import time
    from computer_agent.training.recorder import DemonstrationRecorder

    config = AgentConfig()
    recorder = DemonstrationRecorder(config)
    save_dir = Path(args.save_dir) / f"demo_{int(time.time())}"
    recorder.start_recording(args.task, save_dir)
    print(f"Recording demonstration for: {args.task}")
    print(f"Save directory: {save_dir}")
    print("Press Ctrl+C to stop recording")

    from computer_agent.agent.action_space import Action, ActionType

    try:
        from pynput import mouse, keyboard

        actions: list[Action] = []

        def on_click(x: int, y: int, button: mouse.Button, pressed: bool) -> None:
            if pressed:
                w, h = recorder.desktop.get_screen_resolution()
                action = Action(
                    action_type=ActionType.CLICK,
                    x=x / w,
                    y=y / h,
                    button="left" if button == mouse.Button.left else "right",
                )
                recorder.record_action(action)

        mouse_listener = mouse.Listener(on_click=on_click)
        mouse_listener.start()

        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        demo_path = recorder.stop_recording()
        print(f"\nSaved demonstration to: {demo_path}")


def handle_train(args: argparse.Namespace) -> None:
    from computer_agent.training.dataset import DemonstrationDataset
    from computer_agent.training.trainer import SupervisedTrainer
    from computer_agent.agent.model import VisionActionTransformer

    data_dir = Path(args.data_dir)
    demo_dirs = [d for d in data_dir.iterdir() if d.is_dir() and (d / "metadata.json").exists()]
    if not demo_dirs:
        print(f"No demonstrations found in {data_dir}")
        return

    print(f"Found {len(demo_dirs)} demonstrations")
    dataset = DemonstrationDataset(demo_dirs)
    model = VisionActionTransformer()
    trainer = SupervisedTrainer(device="cpu")

    save_dir = Path(args.save_dir)
    losses = trainer.train(
        model, dataset, epochs=args.epochs, lr=args.lr, save_dir=save_dir
    )
    print(f"Training complete. Final loss: {losses['total_loss'][-1]:.4f}")
    print(f"Checkpoints saved to: {save_dir / 'checkpoints'}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    handlers = {
        "run": handle_run,
        "record": handle_record,
        "train": handle_train,
        "status": lambda a=None: handle_status(),
    }

    handler = handlers.get(args.command)
    if handler:
        if args.command == "status":
            handler()
        else:
            handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
