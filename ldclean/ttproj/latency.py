"""Step 2: exact inference latency benchmark for 1-pass and TT operators."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ..data.clevrer import load_group
from ..training.latents import latent_of
from .common import (
    build_formal_plan,
    clear_cuda,
    load_arm_decoder,
    load_codec,
    load_locked,
    micro_batch_for,
    resolve_external,
    restore_decoder_state,
    snapshot_decoder_state,
    write_json_file,
)
from .config import (
    CODECS,
    K_MAIN,
    METHODS,
    SEED,
    SIZE,
    STRIDE,
    latency_path,
)
from .projection import project

OPERATORS = ("D0", "D1", "D2", "TT-Pixel", "TT-Latent")


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure(fn: Callable[[torch.Tensor], Any], z: torch.Tensor, *,
             batch_size: int, warmup: int, repeats: int,
             device: str) -> dict[str, Any]:
    zb = z[:batch_size].to(device)
    for _ in range(warmup):
        fn(zb)
    _sync(device)
    per_frame_ms: list[float] = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        fn(zb)
        _sync(device)
        t1 = time.perf_counter()
        per_frame_ms.append((t1 - t0) * 1000.0 / batch_size)
    array = np.asarray(per_frame_ms, dtype=float)
    median = float(np.median(array))
    return {
        "batch_size": int(batch_size),
        "ms_per_frame_median": median,
        "ms_per_frame_mean": float(array.mean()),
        "ms_per_frame_std": float(array.std()),
        "ms_per_frame_min": float(array.min()),
        "ms_per_frame_max": float(array.max()),
        "batch_ms_median": float(median * batch_size),
        "repeats": int(repeats),
        "warmup": int(warmup),
    }


def run_latency(root: Path, *, external: Mapping[str, str] | None = None,
                device: str = "cuda", codecs: Sequence[str] = CODECS,
                warmup: int = 5, repeats: int = 20,
                batch_sizes: Sequence[int] = (1, 16),
                micro_batch_override: int = 0,
                seed: int = SEED, force: bool = False) -> dict[str, Any]:
    root = Path(root)
    external = dict(external) if external is not None else resolve_external(root)
    output = latency_path(root)
    if output.is_file() and not force:
        print(f"latency already exists: {output} (use --force to rerun)",
              flush=True)
        return read_latency(output)

    locked = load_locked(root)
    plan, _ = build_formal_plan(root, external)
    max_batch = max(int(size) for size in batch_sizes)
    clips_needed = max(1, int(math.ceil(max_batch / 8)))
    pixels = load_group(plan[:clips_needed], STRIDE, SIZE)
    available_frames = clips_needed * 8
    if max_batch > available_frames:
        raise ValueError(f"batch size {max_batch} exceeds {available_frames} frames")
    started = time.time()
    operators: dict[str, dict[str, Any]] = {
        name: {} for name in OPERATORS
    }

    for codec_name in codecs:
        codec = load_codec(codec_name, external, device=device, size=SIZE)
        micro_batch = micro_batch_for(codec_name, micro_batch_override)
        latents = latent_of(pixels, codec, 8, 32, SIZE).reshape(
            -1, codec.channels, codec.hw, codec.hw).float()
        base_decoder = snapshot_decoder_state(codec)

        def decode_1pass(z: torch.Tensor):
            with torch.no_grad():
                return codec.decode(z).float().clamp(0.0, 1.0)

        def make_tt(method: str):
            entry = locked[codec_name][method]
            lr = float(entry["lr"])
            steps = int(entry["steps"])
            mb = int(entry.get("micro_batch", micro_batch))

            def run_tt(z: torch.Tensor):
                # Decode-only operator timing (matches the spec's cost model):
                # TT-Pixel = 1 D0 forward + K E_c fwd/bwd;
                # TT-Latent = K full (D0 + E_c) fwd/bwd + 1 final D0 forward.
                out = project(
                    codec, z, method, lr=lr, steps=steps,
                    micro_batch=mb, diagnostics=False,
                    with_feedback=False)
                return out.frames

            return run_tt, {"lr": lr, "steps": steps, "micro_batch": mb}

        # D0 original decoder.
        for bs in batch_sizes:
            operators["D0"].setdefault(codec_name, {})[f"bs{bs}"] = _measure(
                decode_1pass, latents, batch_size=int(bs), warmup=warmup,
                repeats=repeats, device=device)
        print(f"latency {codec_name}: D0 done", flush=True)

        # D1 reconstruction decoder.
        load_arm_decoder(codec, root, "decoder_recon", codec_name,
                         role="latency_D1", seed=seed)
        for bs in batch_sizes:
            operators["D1"].setdefault(codec_name, {})[f"bs{bs}"] = _measure(
                decode_1pass, latents, batch_size=int(bs), warmup=warmup,
                repeats=repeats, device=device)
        print(f"latency {codec_name}: D1 done", flush=True)

        # D2 idempotence decoder.
        load_arm_decoder(codec, root, "decoder_idem", codec_name,
                         role="latency_D2", seed=seed)
        for bs in batch_sizes:
            operators["D2"].setdefault(codec_name, {})[f"bs{bs}"] = _measure(
                decode_1pass, latents, batch_size=int(bs), warmup=warmup,
                repeats=repeats, device=device)
        print(f"latency {codec_name}: D2 done", flush=True)

        # TT operators always start from the original D0 decoder.
        restore_decoder_state(codec, base_decoder)
        for op_name, method in (("TT-Pixel", "tt_pixel"),
                                ("TT-Latent", "tt_latent")):
            fn, config = make_tt(method)
            for bs in batch_sizes:
                operators[op_name].setdefault(codec_name, {})[
                    f"bs{bs}"] = _measure(
                        fn, latents, batch_size=int(bs), warmup=warmup,
                        repeats=repeats, device=device)
            operators[op_name][codec_name]["config"] = config
            print(f"latency {codec_name}: {op_name} done", flush=True)

        restore_decoder_state(codec, base_decoder)
        del codec, latents
        clear_cuda()

    # Per-codec overhead relative to the D2 1-pass operator.
    for op_name in OPERATORS:
        for codec_name in codecs:
            entry = operators[op_name][codec_name]
            overhead: dict[str, float] = {}
            for bs in batch_sizes:
                key = f"bs{bs}"
                d2_ms = float(
                    operators["D2"][codec_name][key]["ms_per_frame_median"])
                op_ms = float(entry[key]["ms_per_frame_median"])
                overhead[key] = op_ms / d2_ms if d2_ms > 0 else float("nan")
            entry["overhead_vs_d2"] = overhead

    summary: dict[str, dict[str, Any]] = {}
    for op_name in OPERATORS:
        summary[op_name] = {}
        for bs in batch_sizes:
            key = f"bs{bs}"
            ms_values = [
                float(operators[op_name][codec][key]["ms_per_frame_median"])
                for codec in codecs
            ]
            overhead_values = [
                float(operators[op_name][codec]["overhead_vs_d2"][key])
                for codec in codecs
            ]
            summary[op_name][key] = {
                "ms_per_frame_mean": float(np.mean(ms_values)),
                "ms_per_frame_by_codec": {
                    codec: float(
                        operators[op_name][codec][key]["ms_per_frame_median"])
                    for codec in codecs
                },
                "overhead_vs_d2_mean": float(np.mean(overhead_values)),
                "overhead_vs_d2_by_codec": {
                    codec: float(operators[op_name][codec]["overhead_vs_d2"][key])
                    for codec in codecs
                },
            }

    payload = {
        "schema_version": 1,
        "experiment": "ttproj_latency",
        "seed": int(seed),
        "device": str(device),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "batch_sizes": [int(value) for value in batch_sizes],
        "operator_definition": (
            "latent -> pixel frame operator per frame; D0/D1/D2 are one decoder "
            "forward; TT-Pixel is 1 D0 initialization forward + K=10 encoder "
            "forward/backward steps; TT-Latent is K=10 full (D0+encoder) "
            "forward/backward steps + 1 final D0 forward. No extra feedback "
            "encoder pass is included. Per-frame latency is total call latency "
            "divided by batch size; median over repeats."
        ),
        "input": {
            "source": f"real latents from first {clips_needed} formal validation clips",
            "frames": available_frames,
            "batch_sizes": [int(value) for value in batch_sizes],
        },
        "locked": {
            codec: {
                method: locked[codec][method]
                for method in METHODS
            }
            for codec in codecs
        },
        "operators": operators,
        "summary": summary,
        "elapsed_s": round(time.time() - started, 1),
    }
    write_json_file(output, payload)
    print(f"wrote {output} in {payload['elapsed_s']}s", flush=True)
    return payload


def read_latency(path: Path) -> dict[str, Any]:
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = ["OPERATORS", "run_latency"]
