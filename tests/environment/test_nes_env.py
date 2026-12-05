import numpy as np
import torch
import pytest

from computer_agent.environment.nes_env import (
    NESButton,
    NUM_NES_ACTIONS,
    nes_action_to_array,
    preprocess_nes_frame,
    BUTTON_INDEX,
)


def test_num_nes_actions():
    assert NUM_NES_ACTIONS == 15


def test_nes_action_to_array_noop():
    arr = nes_action_to_array(NESButton.NOOP)
    assert arr.sum() == 0
    assert arr.shape == (9,)


def test_nes_action_to_array_single_button():
    arr = nes_action_to_array(NESButton.A)
    assert arr[BUTTON_INDEX["A"]] == 1
    assert arr.sum() == 1


def test_nes_action_to_array_combo():
    arr = nes_action_to_array(NESButton.RIGHT_A)
    assert arr[BUTTON_INDEX["RIGHT"]] == 1
    assert arr[BUTTON_INDEX["A"]] == 1
    assert arr.sum() == 2


def test_preprocess_nes_frame():
    frame = np.random.randint(0, 256, (240, 256, 3), dtype=np.uint8)
    tensor = preprocess_nes_frame(frame)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0


def test_all_buttons_produce_valid_arrays():
    for btn in NESButton:
        arr = nes_action_to_array(btn)
        assert arr.shape == (9,)
        assert arr.dtype == np.int8
        assert all(v in (0, 1) for v in arr)
