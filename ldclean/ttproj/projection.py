"""Training-free inference-time projection operators TT-Pixel and TT-Latent.

Both operators receive a predicted latent ``zhat`` (never a ground-truth
latent) and return a pixel frame in [0,1] together with the frozen encoder's
feedback latent and the achieved relative latent residual.  All model
parameters are frozen and kept in eval mode; only the optimization variable
(pixels for TT-Pixel, a latent preimage for TT-Latent) receives gradients.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import ALPHA, K_MAIN, METHODS


@dataclass
class ProjectionOutput:
    frames: torch.Tensor
    feedback: torch.Tensor | None
    residual: torch.Tensor | None
    initial_frames: torch.Tensor | None = None
    initial_feedback: torch.Tensor | None = None
    initial_residual: torch.Tensor | None = None
    l1_change: torch.Tensor | None = None


def relative_r(pred: torch.Tensor, target: torch.Tensor,
               eps: float = 1e-6) -> torch.Tensor:
    """Per-sample ``||pred - target||_2^2 / max(||target||_2^2, eps)``.

    The ratio is computed over the flattened latent ``C x h x w``.  It is
    equivalent to the clean-room ``relative_mse`` definition whenever the
    target norm is well above the floor.
    """
    pred = pred.float()
    target = target.float()
    numerator = (pred - target).flatten(1).pow(2).sum(1)
    denominator = target.flatten(1).pow(2).sum(1).clamp_min(eps)
    return numerator / denominator


def frame_psnr(pred: torch.Tensor, target: torch.Tensor,
               eps: float = 1e-12) -> torch.Tensor:
    """Per-frame PSNR between two ``[N,3,H,W]`` tensors in [0,1]."""
    mse = (pred.float() - target.float()).flatten(1).pow(2).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(eps))


def _freeze(codec) -> None:
    model = getattr(codec, "model", None)
    if model is not None:
        model.requires_grad_(False)
        model.eval()


def _tt_pixel_chunk(codec, z: torch.Tensor, lr: float, steps: int,
                    diagnostics: bool, with_feedback: bool
                    ) -> tuple[torch.Tensor | None, ...]:
    with torch.no_grad():
        x0 = codec.decode(z).float().clamp(0.0, 1.0)

    x = x0.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        encoded = codec.encode_grad(x).float()
        residual = relative_r(encoded, z)
        l1 = (x - x0).abs().flatten(1).mean(1)
        # Sum over independent frames: each frame's gradient is then exactly
        # its standalone objective gradient, so Adam updates do not depend on
        # how many frames share a micro-batch.
        loss = (l1 + ALPHA * residual).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            x.clamp_(0.0, 1.0)

    with torch.no_grad():
        frames = x.detach().float()
        if with_feedback:
            feedback = codec.encode(frames).float()
            residual = relative_r(feedback, z)
        else:
            feedback = None
            residual = None
        if diagnostics:
            initial_feedback = codec.encode(x0).float()
            initial_residual = relative_r(initial_feedback, z)
            l1_change = (frames - x0).abs().flatten(1).mean(1)
        else:
            initial_feedback = None
            initial_residual = None
            l1_change = None
    initial_frames = x0 if diagnostics else None
    return (frames, feedback, residual, initial_frames, initial_feedback,
            initial_residual, l1_change)


def _tt_latent_chunk(codec, z: torch.Tensor, lr: float, steps: int,
                     diagnostics: bool, with_feedback: bool
                     ) -> tuple[torch.Tensor | None, ...]:
    z_leaf = z.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([z_leaf], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        x_raw = codec.decode(z_leaf).float()
        # Key straight-through clamp: forward is strictly in [0,1], while
        # backward passes gradients through the clamped dead zone unchanged.
        x_hat = x_raw + (x_raw.clamp(0.0, 1.0) - x_raw).detach()
        encoded = codec.encode_grad(x_hat).float()
        loss = relative_r(encoded, z).sum()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        frames = codec.decode(z_leaf.detach()).float().clamp(0.0, 1.0)
        if with_feedback:
            feedback = codec.encode(frames).float()
            residual = relative_r(feedback, z)
        else:
            feedback = None
            residual = None
        if diagnostics:
            initial_frames = codec.decode(z).float().clamp(0.0, 1.0)
            initial_feedback = codec.encode(initial_frames).float()
            initial_residual = relative_r(initial_feedback, z)
            l1_change = (frames - initial_frames).abs().flatten(1).mean(1)
        else:
            initial_frames = None
            initial_feedback = None
            initial_residual = None
            l1_change = None
    return (frames, feedback, residual, initial_frames, initial_feedback,
            initial_residual, l1_change)


@dataclass
class TrajectorySnapshot:
    frames: torch.Tensor
    feedback: torch.Tensor
    residual: torch.Tensor
    l1_change: torch.Tensor


def _concat_or_none(values: list[torch.Tensor | None]) -> torch.Tensor | None:
    if not values or values[0] is None:
        return None
    return torch.cat([value for value in values if value is not None], dim=0)


def project(codec, zhat: torch.Tensor, method: str, *, lr: float,
            steps: int = K_MAIN, micro_batch: int = 8,
            diagnostics: bool = False, with_feedback: bool = True
            ) -> ProjectionOutput:
    """Project a predicted latent with TT-Pixel or TT-Latent.

    Parameters
    ----------
    codec:
        Frozen RAEv2 codec adapter (original D0 decoder is used as the
        initialization / image-space parametrization).
    zhat:
        ``[N,C,h,w]`` predicted latents.  Ground-truth latents are never
        accepted implicitly; callers pass predictor outputs or, only in the
        offline calibration script, real single-frame latents explicitly.
    method:
        ``"tt_pixel"`` or ``"tt_latent"``.
    lr:
        Locked Adam learning rate.
    steps:
        Number of Adam iterations K (main budget K=10).
    micro_batch:
        Number of frames optimized together inside each independent chunk.
    diagnostics:
        When True also return the D0-initial frame, its residual, and the
        L1 change to the projected frame (used by calibration/qualitative).
    """
    if method not in METHODS:
        raise ValueError(f"unknown projection method {method!r}")
    if not float(lr) > 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if int(steps) <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if int(micro_batch) <= 0:
        raise ValueError(f"micro_batch must be positive, got {micro_batch}")
    if zhat.ndim != 4:
        raise ValueError(f"zhat must be [N,C,h,w], got {tuple(zhat.shape)}")

    _freeze(codec)
    device = torch.device(getattr(codec, "device", zhat.device))
    z_all = zhat.detach().to(device=device, dtype=torch.float32)

    outputs: list[tuple[torch.Tensor, ...]] = []
    chunk_fn = _tt_pixel_chunk if method == "tt_pixel" else _tt_latent_chunk
    for start in range(0, z_all.shape[0], int(micro_batch)):
        z_chunk = z_all[start:start + int(micro_batch)]
        outputs.append(chunk_fn(codec, z_chunk, float(lr), int(steps),
                                bool(diagnostics), bool(with_feedback)))

    fields = list(zip(*outputs))
    frames = torch.cat(fields[0], dim=0)
    feedback = _concat_or_none(fields[1]) if with_feedback else None
    residual = _concat_or_none(fields[2]) if with_feedback else None
    initial_frames = _concat_or_none(fields[3]) if diagnostics else None
    initial_feedback = _concat_or_none(fields[4]) if diagnostics else None
    initial_residual = _concat_or_none(fields[5]) if diagnostics else None
    l1_change = _concat_or_none(fields[6]) if diagnostics else None
    return ProjectionOutput(
        frames=frames.detach().float(),
        feedback=(feedback.detach().float()
                  if feedback is not None else None),
        residual=(residual.detach().float()
                  if residual is not None else None),
        initial_frames=(initial_frames.detach().float()
                        if initial_frames is not None else None),
        initial_feedback=(initial_feedback.detach().float()
                          if initial_feedback is not None else None),
        initial_residual=(initial_residual.detach().float()
                          if initial_residual is not None else None),
        l1_change=(l1_change.detach().float()
                   if l1_change is not None else None),
    )


def _tt_pixel_trajectory_chunk(codec, z: torch.Tensor, lr: float,
                               snapshot_steps: list[int]
                               ) -> dict[int, tuple[torch.Tensor, ...]]:
    with torch.no_grad():
        x0 = codec.decode(z).float().clamp(0.0, 1.0)
    wanted = set(int(step) for step in snapshot_steps)
    max_step = max(wanted)
    x = x0.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=float(lr))
    snapshots: dict[int, tuple[torch.Tensor, ...]] = {}
    for step in range(1, max_step + 1):
        optimizer.zero_grad(set_to_none=True)
        encoded = codec.encode_grad(x).float()
        residual = relative_r(encoded, z)
        l1 = (x - x0).abs().flatten(1).mean(1)
        loss = (l1 + ALPHA * residual).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            x.clamp_(0.0, 1.0)
        if step in wanted:
            with torch.no_grad():
                # Clone: x is updated in-place by the following Adam steps.
                frames = x.detach().float().clone()
                feedback = codec.encode(frames).float()
                snapshot_residual = relative_r(feedback, z)
                l1_change = (frames - x0).abs().flatten(1).mean(1)
            snapshots[step] = (frames, feedback, snapshot_residual, l1_change)
    return snapshots


def _tt_latent_trajectory_chunk(codec, z: torch.Tensor, lr: float,
                                snapshot_steps: list[int]
                                ) -> dict[int, tuple[torch.Tensor, ...]]:
    wanted = set(int(step) for step in snapshot_steps)
    max_step = max(wanted)
    with torch.no_grad():
        initial_frames = codec.decode(z).float().clamp(0.0, 1.0)
    z_leaf = z.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([z_leaf], lr=float(lr))
    snapshots: dict[int, tuple[torch.Tensor, ...]] = {}
    for step in range(1, max_step + 1):
        optimizer.zero_grad(set_to_none=True)
        x_raw = codec.decode(z_leaf).float()
        x_hat = x_raw + (x_raw.clamp(0.0, 1.0) - x_raw).detach()
        encoded = codec.encode_grad(x_hat).float()
        loss = relative_r(encoded, z).sum()
        loss.backward()
        optimizer.step()
        if step in wanted:
            with torch.no_grad():
                frames = codec.decode(z_leaf.detach()).float().clamp(0.0, 1.0)
                feedback = codec.encode(frames).float()
                snapshot_residual = relative_r(feedback, z)
                l1_change = (frames - initial_frames).abs().flatten(1).mean(1)
            snapshots[step] = (frames, feedback, snapshot_residual, l1_change)
    return snapshots


def project_trajectory(codec, zhat: torch.Tensor, method: str, *, lr: float,
                       snapshot_steps: tuple[int, ...] | list[int],
                       micro_batch: int = 8
                       ) -> dict[int, TrajectorySnapshot]:
    """Run one Adam trajectory and snapshot at several step counts.

    Snapshots are mathematically identical to separate ``project(...)`` calls
    with the corresponding ``steps`` because the optimizer state and model
    are untouched between snapshots; calibration uses this to avoid rerunning
    K=5/10/20 separately.
    """
    if method not in METHODS:
        raise ValueError(f"unknown projection method {method!r}")
    if not float(lr) > 0:
        raise ValueError(f"lr must be positive, got {lr}")
    steps = sorted({int(step) for step in snapshot_steps})
    if not steps or steps[0] <= 0:
        raise ValueError(f"snapshot_steps must be positive, got {snapshot_steps!r}")
    if int(micro_batch) <= 0:
        raise ValueError(f"micro_batch must be positive, got {micro_batch}")
    if zhat.ndim != 4:
        raise ValueError(f"zhat must be [N,C,h,w], got {tuple(zhat.shape)}")

    _freeze(codec)
    device = torch.device(getattr(codec, "device", zhat.device))
    z_all = zhat.detach().to(device=device, dtype=torch.float32)
    chunk_fn = (_tt_pixel_trajectory_chunk if method == "tt_pixel"
                else _tt_latent_trajectory_chunk)
    outputs: list[dict[int, tuple[torch.Tensor, ...]]] = []
    for start in range(0, z_all.shape[0], int(micro_batch)):
        z_chunk = z_all[start:start + int(micro_batch)]
        outputs.append(chunk_fn(codec, z_chunk, float(lr), steps))

    merged: dict[int, TrajectorySnapshot] = {}
    for step in steps:
        fields = [chunk[step] for chunk in outputs]
        merged[step] = TrajectorySnapshot(
            frames=torch.cat([item[0] for item in fields], dim=0).detach().float(),
            feedback=torch.cat([item[1] for item in fields], dim=0).detach().float(),
            residual=torch.cat([item[2] for item in fields], dim=0).detach().float(),
            l1_change=torch.cat([item[3] for item in fields], dim=0).detach().float(),
        )
    return merged


__all__ = [
    "ProjectionOutput",
    "TrajectorySnapshot",
    "frame_psnr",
    "project",
    "project_trajectory",
    "relative_r",
]
