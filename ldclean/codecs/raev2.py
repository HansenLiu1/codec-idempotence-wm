"""Frozen RAEv2 k1 codec adapter.

Third-party network definitions stay in the pinned RAEv2 checkout.  This
module only owns path resolution, offline loading, and the encode/decode
interface used by the clean-room experiments.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

CODECS = {
    "dinov2s": {
        "encoder": "dinov2-vit-s",
        "channels": 384,
        "relative": "RAE/raev2_dinov2s_k1_imagenet_codec",
    },
    "dinov3l": {
        "encoder": "dinov3-vit-l16",
        "channels": 1024,
        "relative": "RAE/raev2_dinov3l_k1_imagenet_codec",
    },
    "siglip2l": {
        "encoder": "siglip2-vit-l",
        "channels": 1024,
        "relative": "RAE/raev2_siglip2l_k1_imagenet_codec",
    },
}

_PATCHED: set[tuple[str, str, str, str]] = set()


@dataclass(frozen=True)
class CodecPaths:
    assets: Path
    raev2_src: Path
    decoder_config: Path
    dinov2_hub: Path
    dinov2_weights: Path
    dinov3_root: Path
    dinov3_weights: Path
    siglip2_hf_cache: Path

    @classmethod
    def from_external(cls, external: Mapping[str, str]) -> CodecPaths:
        def get(key: str) -> Path:
            if key not in external:
                raise KeyError(f"missing external path {key!r}")
            return Path(external[key])

        return cls(
            assets=get("assets"),
            raev2_src=get("raev2_src"),
            decoder_config=get("raev2_decoder_config"),
            dinov2_hub=get("dinov2_hub"),
            dinov2_weights=get("dinov2_weights"),
            dinov3_root=get("dinov3_root"),
            dinov3_weights=get("dinov3_weights"),
            siglip2_hf_cache=get("siglip2_hf_cache"),
        )


def _install_local_loaders(paths: CodecPaths) -> None:
    key = (str(paths.dinov2_hub), str(paths.dinov2_weights),
           str(paths.dinov3_root), str(paths.dinov3_weights))
    if key in _PATCHED:
        return

    if str(paths.raev2_src) not in sys.path:
        sys.path.insert(0, str(paths.raev2_src))

    original_hub_load = torch.hub.load

    def local_hub_load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2":
            kwargs.setdefault("pretrained", False)
            net = original_hub_load(str(paths.dinov2_hub), model,
                                    *args, source="local", **kwargs)
            state = torch.load(paths.dinov2_weights, map_location="cpu",
                               weights_only=False)
            missing, unexpected = net.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"DINOv2 state mismatch: missing={missing} "
                    f"unexpected={unexpected}")
            return net
        return original_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = local_hub_load

    from encoders.models import dinov3_loader

    def local_load_dinov3(name: str):
        net = torch.hub.load(str(paths.dinov3_root / "native" / "dino_source"),
                             name, source="local", pretrained=False)
        state = torch.load(paths.dinov3_weights, map_location="cpu",
                           weights_only=False)
        net.load_state_dict(state, strict=True)
        return net

    dinov3_loader.load_dinov3 = local_load_dinov3
    _PATCHED.add(key)


def _check_decoder(model, name: str, decoder_path: Path) -> None:
    saved = torch.load(decoder_path, map_location="cpu", weights_only=False)
    current = model.decoder.state_dict()
    missing = sorted(set(current) - set(saved))
    unexpected = sorted(set(saved) - set(current))
    if missing or unexpected:
        raise RuntimeError(
            f"{name}: decoder keys mismatch, missing {len(missing)} "
            f"{missing[:5]}, unexpected {len(unexpected)} {unexpected[:5]}")


class Codec:
    """Frozen encoder/decoder pair with the interface the trainer uses."""

    def __init__(self, name: str, paths: CodecPaths, *,
                 device: str = "cuda", resolution: int = 256):
        if name not in CODECS:
            raise ValueError(f"unknown codec {name!r}; expected {sorted(CODECS)}")
        spec = CODECS[name]
        self.name = name
        self.channels = int(spec["channels"])
        self.resolution = resolution
        self.hw = resolution // 16
        self.requested_device = torch.device(device)
        self.device = torch.device(device)

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ["HF_HUB_CACHE"] = str(paths.siglip2_hf_cache)
        _install_local_loaders(paths)

        from stage1.rae import RAE

        codec_dir = paths.assets / spec["relative"]
        decoder_path = codec_dir / "decoder.pt"
        self.model = RAE(
            encoder_name=spec["encoder"],
            resolution=resolution,
            decoder_config_path=str(paths.decoder_config),
            decoder_patch_size=16,
            pretrained_decoder_path=str(decoder_path),
            normalization_stat_path=str(codec_dir / "stats.pt"),
            noise_tau=0.0,
        ).to(device).eval()
        self.model.requires_grad_(False)
        _check_decoder(self.model, name, decoder_path)

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """``[N,3,H,W]`` in [0,1] -> ``[N,C,16,16]``."""
        frames = frames.to(self.device).clamp(0.0, 1.0)
        return self.model.encode(frames)

    def encode_grad(self, frames: torch.Tensor) -> torch.Tensor:
        """Differentiable encoder; E stays frozen but gradients reach pixels."""
        frames = frames.to(self.device).clamp(0.0, 1.0)
        pixels = frames * 255.0
        height, width = pixels.shape[-2:]
        if height != self.model.resolution or width != self.model.resolution:
            pixels = torch.nn.functional.interpolate(
                pixels, size=(self.model.resolution, self.model.resolution),
                mode="bicubic", align_corners=False)
        tokens = self.model.encoder(pixels)
        batch, count, channels = tokens.shape
        side = round(count ** 0.5)
        if side * side != count:
            raise RuntimeError(f"encoder returned {count} tokens")
        latents = tokens.transpose(1, 2).view(batch, channels, side, side)
        if self.model.do_normalization:
            mean = (self.model.latent_mean.to(latents.device)
                    if self.model.latent_mean is not None else 0)
            var = (self.model.latent_var.to(latents.device)
                   if self.model.latent_var is not None else 1)
            latents = (latents - mean) / torch.sqrt(var + self.model.eps)
        return latents

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Differentiable decoder on purpose."""
        return self.model.decode(latents.to(self.device))

    @torch.no_grad()
    def roundtrip(self, frames: torch.Tensor, chunk: int = 16) -> torch.Tensor:
        shape = frames.shape
        flat = frames.reshape(-1, *shape[-3:])
        out = []
        for piece in flat.split(chunk):
            out.append(self.decode(self.encode(piece)).float().clamp(0.0, 1.0))
        return torch.cat(out).reshape(shape)

    def to_cpu(self) -> None:
        self.model.to("cpu")
        self.device = torch.device("cpu")

    def to_accel(self) -> None:
        self.model.to(self.requested_device)
        self.device = self.requested_device

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


def build(name: str, external: Mapping[str, str], *,
          device: str = "cuda", resolution: int = 256) -> Codec:
    return Codec(name, CodecPaths.from_external(external),
                 device=device, resolution=resolution)


__all__ = ["CODECS", "Codec", "CodecPaths", "build"]
