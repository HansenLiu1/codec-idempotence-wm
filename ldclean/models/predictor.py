"""Frame-causal latent predictor F.

Architecture is fixed by the protocol: width = codec channels, six pre-norm
blocks, GELU FFN, 2D spatial position encoding, optional temporal embedding
(off by default), block-causal attention, and a zero-initialized residual head.
"""

from __future__ import annotations

import torch
from torch import nn

FRAMES = 8
CONTEXT_FRAMES = 7
SUPERVISE_START = 3
SUPERVISE_END = 8
POSITIONS = SUPERVISE_END - SUPERVISE_START
LATENT_HW = 16


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y, _ = self.attn(y, y, y, attn_mask=mask, need_weights=False)
        x = x + y
        return x + self.mlp(self.norm2(x))


def frame_causal_mask(frames: int, tokens: int, device: torch.device
                      ) -> torch.Tensor:
    frame_ids = torch.arange(frames, device=device).repeat_interleave(tokens)
    blocked = frame_ids[None, :] > frame_ids[:, None]
    mask = torch.zeros(frames * tokens, frames * tokens, device=device)
    mask.masked_fill_(blocked, float("-inf"))
    return mask


class Predictor(nn.Module):
    def __init__(self, dim: int = 384, hw: int = LATENT_HW,
                 depth: int = 6, heads: int | None = None,
                 time_pos: bool = False, max_frames: int = FRAMES):
        super().__init__()
        heads = heads or max(1, dim // 64)
        self.hw = hw
        self.dim = dim
        self.max_frames = max_frames
        self.stem = nn.Linear(dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, hw * hw, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.temporal = None
        if time_pos:
            self.temporal = nn.Parameter(torch.zeros(1, max_frames, 1, dim))
            nn.init.trunc_normal_(self.temporal, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self._masks: dict[int, torch.Tensor] = {}

    def forward(self, history: torch.Tensor,
                return_all: bool = False) -> torch.Tensor:
        """``[B,T,C,H,W]`` -> next latent, or all per-position predictions."""
        b, t, c, h, w = history.shape
        if self.temporal is not None and t > self.max_frames:
            raise ValueError(f"history has {t} frames, max {self.max_frames}")
        x = history.permute(0, 1, 3, 4, 2).reshape(b, t, h * w, c)
        x = self.stem(x) + self.pos
        if self.temporal is not None:
            x = x + self.temporal[:, self.max_frames - t:]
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


__all__ = [
    "CONTEXT_FRAMES",
    "FRAMES",
    "LATENT_HW",
    "POSITIONS",
    "SUPERVISE_END",
    "SUPERVISE_START",
    "Predictor",
    "frame_causal_mask",
]
