from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0

from computer_agent.agent.action_space import (
    Action,
    ActionType,
    NUM_ACTION_TYPES,
    decode_action,
)


class Tokenizer:
    PAD = 0
    UNK = 1
    BOS = 2
    EOS = 3
    VOCAB_SIZE = 256

    def __init__(self) -> None:
        self._char_to_id: dict[str, int] = {}
        self._id_to_char: dict[int, str] = {}
        offset = 4
        for i in range(32, 127):
            ch = chr(i)
            idx = offset + (i - 32)
            self._char_to_id[ch] = idx
            self._id_to_char[idx] = ch

    def encode(self, text: str, max_len: int = 128) -> torch.Tensor:
        ids = [self.BOS]
        for ch in text:
            ids.append(self._char_to_id.get(ch, self.UNK))
        ids.append(self.EOS)
        if len(ids) < max_len:
            ids.extend([self.PAD] * (max_len - len(ids)))
        else:
            ids = ids[:max_len]
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, tensor: torch.Tensor) -> str:
        chars: list[str] = []
        for idx in tensor.tolist():
            if idx in (self.PAD, self.BOS, self.EOS):
                continue
            if idx == self.UNK:
                chars.append("�")
                continue
            ch = self._id_to_char.get(idx)
            if ch is not None:
                chars.append(ch)
        return "".join(chars)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class VisionActionTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        text_seq_len: int = 128,
        num_key_combos: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.text_seq_len = text_seq_len
        self.vocab_size = vocab_size
        self.num_key_combos = num_key_combos

        backbone = efficientnet_b0(weights=None)
        self.vision_features = nn.Sequential(*list(backbone.children())[:-2])
        self.vision_pool = nn.AdaptiveAvgPool2d(1)
        self.vision_proj = nn.Linear(1280, d_model)

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
        )

        self.action_type_head = nn.Linear(d_model, NUM_ACTION_TYPES)
        self.click_head = nn.Linear(d_model, 2)
        self.text_head = nn.Linear(d_model, text_seq_len * vocab_size)
        self.key_head = nn.Linear(d_model, num_key_combos)
        self.scroll_head = nn.Linear(d_model, 4)
        self.ps_head = nn.Linear(d_model, text_seq_len * vocab_size)

        self._tokenizer = Tokenizer()

    def forward(
        self,
        screenshot: torch.Tensor,
        task_tokens: torch.Tensor,
        action_history_tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = screenshot.shape[0]

        vis = self.vision_features(screenshot)
        vis = self.vision_pool(vis).flatten(1)
        vis = self.vision_proj(vis)

        ctx_input = torch.cat([task_tokens, action_history_tokens], dim=1)
        ctx_emb = self.token_embedding(ctx_input)
        ctx_emb = self.pos_encoding(ctx_emb)
        ctx_out = self.context_encoder(ctx_emb)
        cls_token = ctx_out[:, 0, :]

        fused = self.fusion(torch.cat([vis, cls_token], dim=1))

        action_type_logits = self.action_type_head(fused)
        click_coords = torch.sigmoid(self.click_head(fused))
        text_logits = self.text_head(fused).view(B, self.text_seq_len, self.vocab_size)
        key_logits = self.key_head(fused)
        scroll_logits = self.scroll_head(fused)
        ps_logits = self.ps_head(fused).view(B, self.text_seq_len, self.vocab_size)

        return {
            "action_type_logits": action_type_logits,
            "click_coords": click_coords,
            "text_logits": text_logits,
            "key_logits": key_logits,
            "scroll_logits": scroll_logits,
            "ps_logits": ps_logits,
        }

    @torch.no_grad()
    def predict(self, observation: Any) -> Action:
        screenshot = observation.screenshot.unsqueeze(0)
        task_tokens = self._tokenizer.encode(
            observation.task_description
        ).unsqueeze(0)

        history_parts: list[str] = []
        for a in observation.action_history[-5:]:
            history_parts.append(f"{a.action_type.name}")
        history_text = " ".join(history_parts) if history_parts else "START"
        history_tokens = self._tokenizer.encode(history_text, max_len=64).unsqueeze(0)

        out = self.forward(screenshot, task_tokens, history_tokens)

        action_idx = out["action_type_logits"].argmax(dim=1).item()
        action_type = ActionType(action_idx)

        coords = out["click_coords"][0]
        x, y = coords[0].item(), coords[1].item()

        text = ""
        if action_type in (ActionType.TYPE, ActionType.POWERSHELL):
            logits_key = "ps_logits" if action_type == ActionType.POWERSHELL else "text_logits"
            token_ids = out[logits_key][0].argmax(dim=1)
            text = self._tokenizer.decode(token_ids)

        key_combo = ""
        if action_type == ActionType.KEY:
            key_idx = out["key_logits"][0].argmax().item()
            key_combo = f"key_{key_idx}"

        scroll_dir = "down"
        if action_type == ActionType.SCROLL:
            dirs = ["up", "down", "left", "right"]
            scroll_dir = dirs[out["scroll_logits"][0].argmax().item()]

        return Action(
            action_type=action_type,
            x=x,
            y=y,
            text=text if action_type == ActionType.TYPE else "",
            powershell_command=text if action_type == ActionType.POWERSHELL else "",
            key_combo=key_combo,
            scroll_direction=scroll_dir,
        )
