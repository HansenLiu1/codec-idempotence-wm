"""C2 probe primitives: round-trip gradients, descent and summaries.

The probe measures how the gradient of the pixel-interface round trip
``D(h(E(G(z))), h(E(G(E(x_t)))))`` relates to the direction that actually
moves a latent towards the next real frame.  ``D`` is the decoder-feature
distance in ``features.py``; ``E`` and ``G`` are the frozen codec.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as nnf

from .features import DecoderFeatureDistance


def stats(values) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return {"n": 0}
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
    }


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(nnf.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def quantize(frame: torch.Tensor) -> torch.Tensor:
    """Clamped [0,1] frame to the nearest uint8 level."""
    return torch.round(frame * 255.0) / 255.0


class StraightThrough(torch.autograd.Function):
    """Forward returns ``value``; backward hands the gradient to ``source``."""

    @staticmethod
    def forward(ctx, source, value):
        return value.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad, None


@torch.no_grad()
def reencode(codec, z: torch.Tensor, quantize_pixels: bool = False
             ) -> tuple[torch.Tensor, float]:
    """``E(G(z))`` with the clamped/optionally quantized frame."""
    frame = codec.decode(z)
    clamped = float(((frame < 0) | (frame > 1)).float().mean())
    frame = frame.clamp(0.0, 1.0)
    if quantize_pixels:
        frame = quantize(frame)
    return codec.encode(frame), clamped


@torch.no_grad()
def roundtrip_loss(codec, distance: DecoderFeatureDistance, z: torch.Tensor,
                   reference: dict[int, torch.Tensor],
                   quantize_pixels: bool = False) -> float:
    reencoded, _ = reencode(codec, z, quantize_pixels)
    return float(distance(distance.capture(reencoded), reference))


def gradient_variants(codec, distance: DecoderFeatureDistance,
                      point: torch.Tensor,
                      reference: dict[int, torch.Tensor],
                      reencoded: torch.Tensor,
                      reencoded_features: dict[int, torch.Tensor],
                      quantize_pixels: bool = False
                      ) -> dict[str, tuple[float, torch.Tensor]]:
    """True full-chain gradient and the two straight-through controls."""

    def chain(rounded: bool) -> tuple[float, torch.Tensor]:
        leaf = point.clone().requires_grad_(True)
        frame = codec.decode(leaf).clamp(0.0, 1.0)
        if rounded:
            frame = StraightThrough.apply(frame, quantize(frame.detach()))
        again = codec.encode_grad(frame)
        value = distance(distance.capture(again), reference)
        grad = torch.autograd.grad(value, leaf)[0]
        return float(value.detach()), grad

    def st_latent() -> tuple[float, torch.Tensor]:
        leaf = point.clone().requires_grad_(True)
        mixed = StraightThrough.apply(leaf, reencoded)
        value = distance(distance.capture(mixed), reference)
        grad = torch.autograd.grad(value, leaf)[0]
        return float(value.detach()), grad

    def st_feature() -> tuple[float, torch.Tensor]:
        leaf = point.clone().requires_grad_(True)
        own = distance.capture(leaf)
        mixed = {
            layer: StraightThrough.apply(own[layer],
                                         reencoded_features[layer])
            for layer in distance.layers
        }
        value = distance(mixed, reference)
        grad = torch.autograd.grad(value, leaf)[0]
        return float(value.detach()), grad

    variants = {
        "true": chain(quantize_pixels),
        "st_latent": st_latent(),
        "st_feature": st_feature(),
    }
    if quantize_pixels:
        variants["true_float"] = chain(False)
    return variants


def finite_descent(codec, distance: DecoderFeatureDistance,
                   point: torch.Tensor,
                   reference: dict[int, torch.Tensor],
                   direction: torch.Tensor, steps: tuple[float, ...],
                   quantize_pixels: bool = False,
                   base: float | None = None) -> dict[float, float]:
    """Loss change after moving ``point`` by ``steps * direction``."""
    if base is None:
        base = roundtrip_loss(
            codec, distance, point, reference, quantize_pixels)
    changes = {}
    for size in steps:
        moved = roundtrip_loss(
            codec, distance, point + size * direction, reference,
            quantize_pixels)
        changes[float(size)] = moved - base
    return changes


def sigma_from_latents(latents: torch.Tensor) -> torch.Tensor:
    """Per-channel std over clips, frames and space, as the NMSE scale."""
    values = latents.double()
    mean = values.mean(dim=(0, 1, 3, 4), keepdim=True)
    variance = (values * values).mean(dim=(0, 1, 3, 4), keepdim=True) \
        - mean * mean
    return variance.clamp_min(1e-8).sqrt().float().flatten().clamp_min(1e-3)


__all__ = [
    "StraightThrough",
    "cosine",
    "finite_descent",
    "gradient_variants",
    "quantize",
    "reencode",
    "roundtrip_loss",
    "sigma_from_latents",
    "stats",
]
