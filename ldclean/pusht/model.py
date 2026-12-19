"""Action-conditioned latent predictor for Push-T.

Identical to the CLEVRER ``Predictor`` except for a per-frame action MLP whose
embedding is broadcast over the 16x16 spatial tokens of the corresponding
frame.  The residual head remains zero-initialized, so at initialization the
model is exactly the copy-previous-frame baseline.
"""

from __future__ import annotations

import torch
from torch import nn

from ..models.predictor import Block, LATENT_HW, frame_causal_mask


class ActionPredictor(nn.Module):
    def __init__(self, dim: int = 384, hw: int = LATENT_HW, depth: int = 6,
                 heads: int | None = None, action_dim: int = 10,
                 max_frames: int = 13):
        super().__init__()
        heads = heads or max(1, dim // 64)
        self.dim = dim
        self.hw = hw
        self.action_dim = action_dim
        self.max_frames = max_frames
        self.stem = nn.Linear(dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, hw * hw, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self._masks: dict[int, torch.Tensor] = {}

    def forward(self, history: torch.Tensor, actions: torch.Tensor,
                return_all: bool = False) -> torch.Tensor:
        """``history [B,t,C,H,W]``, ``actions [B,t,10]`` -> next latent."""
        b, t, c, h, w = history.shape
        if actions.shape[:2] != (b, t) or actions.shape[2] != self.action_dim:
            raise ValueError(
                f"actions {tuple(actions.shape)} incompatible with history "
                f"{tuple(history.shape)}")
        x = history.permute(0, 1, 3, 4, 2).reshape(b, t, h * w, c)
        action_emb = self.action_mlp(actions)  # [B, t, C]
        x = self.stem(x) + self.pos + action_emb[:, :, None, :]
        x = x.reshape(b, t * h * w, c)
        mask = self._masks.get(t)
        if mask is None or mask.device != x.device:
            with torch.inference_mode(False):
                mask = frame_causal_mask(t, h * w, x.device)
            self._masks[t] = mask
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x).reshape(b, t, h, w, c)
        delta = self.head(x).permute(0, 1, 4, 2, 3)
        predictions = history + delta
        if return_all:
            return predictions
        return predictions[:, -1]


def build_action_predictor(channels: int, hw: int = 16, depth: int = 6,
                           heads: int | None = None, action_dim: int = 10
                           ) -> ActionPredictor:
    return ActionPredictor(dim=int(channels), hw=int(hw), depth=int(depth),
                           heads=heads, action_dim=int(action_dim))


def load_action_predictor(checkpoint_path, device: str = "cuda"):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    params = state.get("params", {})
    model_params = params.get("model", {})
    channels = int(state["channels"])
    hw = int(state.get("hw", 16))
    heads = int(model_params.get("heads") or max(1, channels // 64))
    model = ActionPredictor(
        dim=channels, hw=hw, depth=int(model_params.get("depth", 6)),
        heads=heads, action_dim=int(model_params.get("action_dim", 10)))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return state, model


__all__ = ["ActionPredictor", "build_action_predictor",
           "load_action_predictor"]
