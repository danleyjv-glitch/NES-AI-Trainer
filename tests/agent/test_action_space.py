import torch
from computer_agent.agent.action_space import (
    ActionType,
    Action,
    encode_action,
    decode_action,
    action_to_dict,
    dict_to_action,
)


def test_action_types_complete():
    assert len(ActionType) == 7
    assert ActionType.CLICK in ActionType
    assert ActionType.POWERSHELL in ActionType
    assert ActionType.TYPE in ActionType
    assert ActionType.KEY in ActionType
    assert ActionType.SCROLL in ActionType
    assert ActionType.WAIT in ActionType
    assert ActionType.SCREENSHOT in ActionType


def test_click_action():
    a = Action(action_type=ActionType.CLICK, x=0.5, y=0.75, button="left")
    assert 0.0 <= a.x <= 1.0
    assert 0.0 <= a.y <= 1.0


def test_encode_decode_roundtrip():
    a = Action(action_type=ActionType.CLICK, x=0.5, y=0.75)
    encoded = encode_action(a)
    assert isinstance(encoded, torch.Tensor)
    decoded = decode_action(encoded, screen_w=1920, screen_h=1080)
    assert decoded.action_type == ActionType.CLICK
    assert abs(decoded.x - 0.5) < 0.01
    assert abs(decoded.y - 0.75) < 0.01


def test_normalized_coordinates():
    a = Action(action_type=ActionType.CLICK, x=0.5, y=0.5)
    decoded = decode_action(encode_action(a), screen_w=2560, screen_h=1440)
    assert decoded.action_type == ActionType.CLICK
    assert abs(decoded.x - 0.5) < 0.01


def test_dict_roundtrip():
    a = Action(action_type=ActionType.POWERSHELL, powershell_command="Get-Process")
    d = action_to_dict(a)
    b = dict_to_action(d)
    assert b.action_type == ActionType.POWERSHELL
    assert b.powershell_command == "Get-Process"


def test_wait_action():
    a = Action(action_type=ActionType.WAIT)
    encoded = encode_action(a)
    decoded = decode_action(encoded, screen_w=1920, screen_h=1080)
    assert decoded.action_type == ActionType.WAIT
