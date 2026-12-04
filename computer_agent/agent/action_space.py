from __future__ import annotations

from enum import IntEnum

import torch
from pydantic import BaseModel, field_validator


class ActionType(IntEnum):
    CLICK = 0
    TYPE = 1
    KEY = 2
    SCROLL = 3
    POWERSHELL = 4
    WAIT = 5
    SCREENSHOT = 6


class Action(BaseModel):
    action_type: ActionType
    x: float = 0.0
    y: float = 0.0
    button: str = "left"
    text: str = ""
    key_combo: str = ""
    scroll_direction: str = "down"
    scroll_amount: int = 3
    powershell_command: str = ""

    @field_validator("x", "y")
    @classmethod
    def clamp_coords(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


NUM_ACTION_TYPES = len(ActionType)
ENCODE_DIM = NUM_ACTION_TYPES + 2  # one-hot action type + x + y


def encode_action(action: Action) -> torch.Tensor:
    tensor = torch.zeros(ENCODE_DIM, dtype=torch.float32)
    tensor[action.action_type.value] = 1.0
    tensor[NUM_ACTION_TYPES] = action.x
    tensor[NUM_ACTION_TYPES + 1] = action.y
    return tensor


def decode_action(tensor: torch.Tensor, screen_w: int, screen_h: int) -> Action:
    action_type_idx = tensor[:NUM_ACTION_TYPES].argmax().item()
    x = float(tensor[NUM_ACTION_TYPES].clamp(0.0, 1.0))
    y = float(tensor[NUM_ACTION_TYPES + 1].clamp(0.0, 1.0))
    return Action(action_type=ActionType(action_type_idx), x=x, y=y)


def action_to_dict(action: Action) -> dict:
    d = action.model_dump()
    d["action_type"] = action.action_type.name
    return d


def dict_to_action(d: dict) -> Action:
    d = dict(d)
    if isinstance(d.get("action_type"), str):
        d["action_type"] = ActionType[d["action_type"]]
    return Action(**d)
