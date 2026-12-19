"""Decoder-feature distance used by the C2 probes.

The RAEv2 decoder is a ViT.  Intermediate layer outputs (patch tokens, CLS
dropped) are compared with a per-layer relative L1 distance and weighted
across layers, following the RAEv2 decoder-feature LPIPS definition.
"""

from __future__ import annotations

import torch


class DecoderFeatureDistance:
    """Weighted relative-L1 distance between decoder-layer features."""

    def __init__(self, codec, layers: tuple[int, ...] = (6, 12, 18, 24, 27),
                 weights: tuple[float, ...] = (0.1, 0.3, 0.3, 0.2, 0.1),
                 eps: float = 1e-6):
        if len(layers) != len(weights):
            raise ValueError("layers and weights must have the same length")
        if not layers:
            raise ValueError("layers must be nonempty")
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError(f"weights must sum to 1, got {sum(weights)}")
        decoder_layers = codec.model.decoder.decoder_layers
        if any(not 0 <= index < len(decoder_layers) for index in layers):
            raise ValueError(
                f"layer index outside 0..{len(decoder_layers) - 1}")
        self.codec = codec
        self.layers = tuple(int(index) for index in layers)
        self.weights = tuple(float(weight) for weight in weights)
        self.eps = float(eps)
        self.modules = tuple(decoder_layers[index] for index in self.layers)

    def capture(self, latents: torch.Tensor) -> dict[int, torch.Tensor]:
        """Run the decoder and return the selected layer outputs."""
        _, captured = self.decode_and_capture(latents)
        return captured

    def decode_and_capture(
        self, latents: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Return decoded pixels and selected layer outputs from one pass."""
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(index: int):
            def hook(module, inputs, output):
                if isinstance(output, (tuple, list)):
                    output = output[0]
                captured[index] = output
            return hook

        for index, module in zip(self.layers, self.modules):
            handles.append(module.register_forward_hook(make_hook(index)))
        try:
            image = self.codec.decode(latents)
        finally:
            for handle in handles:
                handle.remove()
        missing = [index for index in self.layers if index not in captured]
        if missing:
            raise RuntimeError(f"decoder layers never ran: {missing}")
        return image, captured

    def __call__(self, prediction: dict[int, torch.Tensor],
                 reference: dict[int, torch.Tensor]) -> torch.Tensor:
        total = None
        for layer, weight in zip(self.layers, self.weights):
            pred_feature = prediction[layer][:, 1:]
            ref_feature = reference[layer][:, 1:]
            difference = (pred_feature - ref_feature).abs().mean()
            scale = ref_feature.abs().mean().detach() + self.eps
            term = weight * difference / scale
            total = term if total is None else total + term
        if total is None:
            raise RuntimeError("no decoder layers selected")
        return total

    def per_layer(self, prediction: dict[int, torch.Tensor],
                  reference: dict[int, torch.Tensor]) -> dict[int, float]:
        values: dict[int, float] = {}
        for layer in self.layers:
            pred_feature = prediction[layer][:, 1:]
            ref_feature = reference[layer][:, 1:]
            difference = (pred_feature - ref_feature).abs().mean()
            scale = ref_feature.abs().mean() + self.eps
            values[layer] = float(difference / scale)
        return values


__all__ = ["DecoderFeatureDistance"]
