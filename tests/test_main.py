from unittest.mock import patch
from computer_agent.main import build_parser, handle_status


def test_parser_subcommands():
    parser = build_parser()
    args = parser.parse_args(["status"])
    assert args.command == "status"


def test_parser_run():
    parser = build_parser()
    args = parser.parse_args(["run", "open notepad"])
    assert args.command == "run"
    assert args.task == "open notepad"


def test_parser_record():
    parser = build_parser()
    args = parser.parse_args(["record", "file management demo"])
    assert args.command == "record"
    assert args.task == "file management demo"


def test_parser_train():
    parser = build_parser()
    args = parser.parse_args(["train", "data/demos"])
    assert args.command == "train"
    assert args.data_dir == "data/demos"


def test_status_runs():
    with patch("computer_agent.main.detect_hardware", return_value={
        "cpu_count": 8, "ram_gb": 16.0, "gpu_available": False,
        "screen_resolution": (1920, 1080)
    }):
        handle_status()
