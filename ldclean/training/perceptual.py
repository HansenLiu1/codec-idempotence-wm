"""Frozen AlexNet LPIPS v0.1 for the D3/D4 decoder arms.

The module implements the LPIPS v0.1 AlexNet trunk and its five calibration
heads.  The weight file ``alexnet.pt`` is not redistributed with this
repository; see ``docs/assets.md`` for how to provide it (or set the
``ALEXNET_LPIPS_WEIGHTS`` environment variable).  The core D0/D1/D2 arms and
the F0 predictor do not require this file.

Inputs to :class:`AlexNetLPIPS` are RGB tensors in ``[0, 1]``.  The wrapper
converts them to the ``[-1, 1]`` range expected by the LPIPS scaling layer.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

FORMAT = "v10-lpips-alexnet-1"
DEFAULT_WEIGHTS = Path(__file__).with_name("weights") / "alexnet.pt"


def resolve_weights_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    env_path = os.environ.get("ALEXNET_LPIPS_WEIGHTS")
    if env_path:
        return Path(env_path)
    return DEFAULT_WEIGHTS
CHANNELS = (64, 192, 384, 256, 256)


def normalize_tensor(feature: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Channel-wise L2 normalisation used by LPIPS."""
    norm = torch.sqrt(torch.sum(feature ** 2, dim=1, keepdim=True))
    return feature / (norm + eps)


def spatial_average(feature: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    return feature.mean([2, 3], keepdim=keepdim)


class ScalingLayer(nn.Module):
    """ImageNet mean/std scaling applied to ``[-1, 1]`` inputs."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "shift", torch.tensor([-.030, -.088, -.188])[None, :, None, None])
        self.register_buffer(
            "scale", torch.tensor([.458, .448, .450])[None, :, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.shift) / self.scale


class AlexNetFeatures(nn.Module):
    """AlexNet convolutional features through ReLU5, sliced as LPIPS does."""

    def __init__(self):
        super().__init__()
        self.slice1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
        )
        self.slice2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        self.slice3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.slice4 = nn.Sequential(
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.slice5 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        relu1 = self.slice1(x)
        relu2 = self.slice2(relu1)
        relu3 = self.slice3(relu2)
        relu4 = self.slice4(relu3)
        relu5 = self.slice5(relu4)
        return relu1, relu2, relu3, relu4, relu5


class NetLinLayer(nn.Module):
    """One LPIPS v0.1 calibration convolution; dropout is inert in eval."""

    def __init__(self, channels: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Dropout(),
            nn.Conv2d(channels, 1, kernel_size=1, stride=1, padding=0,
                      bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class LPIPSAlexNet(nn.Module):
    """LPIPS v0.1 with the AlexNet trunk; output shape ``[B, 1, 1, 1]``."""

    def __init__(self):
        super().__init__()
        self.scaling_layer = ScalingLayer()
        self.net = AlexNetFeatures()
        self.lin0 = NetLinLayer(CHANNELS[0])
        self.lin1 = NetLinLayer(CHANNELS[1])
        self.lin2 = NetLinLayer(CHANNELS[2])
        self.lin3 = NetLinLayer(CHANNELS[3])
        self.lin4 = NetLinLayer(CHANNELS[4])
        # A plain list keeps the LPIPS checkpoint keys as lin0...lin4.
        self.lins = [self.lin0, self.lin1, self.lin2, self.lin3, self.lin4]
        self.channels = CHANNELS
        self.layers = len(CHANNELS)

    def forward(self, in0: torch.Tensor, in1: torch.Tensor) -> torch.Tensor:
        """Compare two RGB tensors in ``[-1, 1]``; return one value per sample."""
        out0 = self.net(self.scaling_layer(in0))
        out1 = self.net(self.scaling_layer(in1))
        value = 0
        for index, (feat0, feat1) in enumerate(zip(out0, out1)):
            diff = (normalize_tensor(feat0) - normalize_tensor(feat1)) ** 2
            value = value + spatial_average(self.lins[index](diff), keepdim=True)
        return value


def load_lpips_alexnet(path: str | Path | None = None, *, device: str = "cpu",
                       strict: bool = True) -> LPIPSAlexNet:
    """Load the local LPIPS checkpoint and return a frozen eval network."""
    weight_path = resolve_weights_path(path)
    if not weight_path.is_file():
        raise FileNotFoundError(
            f"AlexNet LPIPS weights not found: {weight_path}. "
            "Place the pinned alexnet.pt there or set ALEXNET_LPIPS_WEIGHTS; "
            "see docs/assets.md. Only the perceptual D3/D4 arms need it.")
    payload = torch.load(weight_path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        if payload.get("format") != FORMAT:
            raise ValueError(f"unexpected AlexNet weight format in {weight_path}")
        state = payload["state_dict"]
    else:
        state = payload
    model = LPIPSAlexNet()
    model.load_state_dict(state, strict=strict)
    return model.to(device).eval().requires_grad_(False)


class AlexNetLPIPS(nn.Module):
    """Convenience wrapper: ``[0, 1]`` images -> scalar mean LPIPS."""

    def __init__(self, path: str | Path | None = None, *, device: str = "cuda"):
        super().__init__()
        self.model = load_lpips_alexnet(path, device=device)

    def forward(self, image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if image.shape != target.shape:
            raise ValueError(
                f"image and target shapes differ: {image.shape} vs {target.shape}")
        image = image.float().clamp(0.0, 1.0)
        target = target.float().clamp(0.0, 1.0)
        value = self.model(image * 2.0 - 1.0, target * 2.0 - 1.0)
        return value.mean()


__all__ = [
    "CHANNELS",
    "DEFAULT_WEIGHTS",
    "FORMAT",
    "AlexNetLPIPS",
    "LPIPSAlexNet",
    "load_lpips_alexnet",
    "resolve_weights_path",
]
