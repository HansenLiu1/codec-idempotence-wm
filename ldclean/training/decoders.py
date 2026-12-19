"""Decoder fine-tuning metrics for the D1-D4 experiments.

Only the decoder is trained; the encoder stays frozen but its gradients are
used by the idempotence term.  D1/D2 use L1 plus an optional relative latent
idempotence term; D3/D4 add frozen AlexNet LPIPS.  The evaluation helpers
also report the optional LPIPS metric when a perceptual model is supplied.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def relative_mse(again: torch.Tensor, target: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
    """Mean per-sample ``||again - target||^2 / ||target||^2``."""
    numerator = (again - target).flatten(1).pow(2).mean(1)
    denominator = target.flatten(1).pow(2).mean(1).clamp_min(eps)
    return (numerator / denominator).mean()


@torch.inference_mode()
def decoder_eval(codec, x: torch.Tensor, z: torch.Tensor,
                 batch: int = 32, lpips=None) -> dict[str, float]:
    """Reconstruction, idempotence and optional LPIPS on a flat frame set."""
    codec.model.decoder.eval()
    total_l1 = total_mse = total_idem = total_lpips = 0.0
    count = 0
    try:
        for start in range(0, len(x), batch):
            stop = min(len(x), start + batch)
            xb = x[start:stop].to(codec.device).float().div_(255.0)
            zb = z[start:stop].to(codec.device).float()
            image = codec.decode(zb).float().clamp(0.0, 1.0)
            again = codec.encode(image)
            total_l1 += float((image - xb).abs().mean()) * len(xb)
            total_mse += float((image - xb).pow(2).mean()) * len(xb)
            total_idem += float(relative_mse(again, zb)) * len(xb)
            if lpips is not None:
                total_lpips += float(lpips(image, xb)) * len(xb)
            count += len(xb)
    finally:
        codec.model.decoder.train()
    total = max(count, 1)
    mse = total_mse / total
    return {
        "l1": total_l1 / total,
        "mse": mse,
        "psnr": 10.0 * math.log10(1.0 / max(mse, 1e-12)),
        "idem": total_idem / total,
        "lpips": total_lpips / total,
        "frames": count,
    }


@torch.inference_mode()
def fixed_point(codec, z0: torch.Tensor, steps: int = 10,
                batch: int = 32) -> dict[int, dict]:
    """Repeated ``E(G(z))`` drift relative to the starting latent.

    The fixed-point trajectory is independent per sample, so frames are
    processed in chunks to keep the decoder batch bounded.
    """
    codec.model.decoder.eval()
    totals = {
        k: {"drift": 0.0, "cos": 0.0, "count": 0}
        for k in range(1, steps + 1)
    }
    try:
        for start in range(0, len(z0), batch):
            chunk = z0[start:start + batch]
            base = chunk.flatten(2).norm(dim=2).clamp_min(1e-9)
            current = chunk
            for k in range(1, steps + 1):
                image = codec.decode(current).float().clamp(0.0, 1.0)
                current = codec.encode(image)
                drift = ((current - chunk).flatten(2).norm(dim=2)
                         / base).mean().item()
                cosine = F.cosine_similarity(
                    current.flatten(2), chunk.flatten(2), dim=2).mean().item()
                totals[k]["drift"] += drift * len(chunk)
                totals[k]["cos"] += cosine * len(chunk)
                totals[k]["count"] += len(chunk)
    finally:
        codec.model.decoder.train()
    result: dict[int, dict] = {}
    for k, values in totals.items():
        count = max(values["count"], 1)
        result[k] = {"drift": values["drift"] / count,
                     "cos": values["cos"] / count}
    return result


__all__ = ["decoder_eval", "fixed_point", "relative_mse"]
