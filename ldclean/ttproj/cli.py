"""Command-line entry point for the CLEVRER TT-projection experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .common import resolve_external
from .config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CODECS,
    DEFAULT_ROOT,
    METHODS,
    PSNR_GUARD_DB,
    SEED,
)


def _split_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ttproj.py",
        description="CLEVRER inference-time TT-Pixel/TT-Latent projection experiments")
    parser.add_argument("--root", default=str(DEFAULT_ROOT),
                        help="working root containing artifacts/ and artifacts_ttproj/ "
                             "(default: repository root)")
    parser.add_argument("--clevrer-root", default=None,
                        help="override CLEVRER dataset root")
    parser.add_argument("--device", default="cuda")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("calibrate", help="Step 1: 16-clip calibration and lr lock")
    p.add_argument("--codecs", default=",".join(CODECS))
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--psnr-guard-db", type=float, default=PSNR_GUARD_DB)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("latency", help="Step 2: latency benchmark")
    p.add_argument("--codecs", default=",".join(CODECS))
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--batch-sizes", default="1,16")
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("rollout", help="Step 3: same-model 5-step pixel rollouts")
    p.add_argument("--codecs", default=",".join(CODECS))
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--encode-batch", type=int, default=8)
    p.add_argument("--frame-batch", type=int, default=32)
    p.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    p.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("handoff", help="Step 4: P1 3x3 zero-shot handoff")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--givers", default=",".join(CODECS))
    p.add_argument("--receivers", default=",".join(CODECS))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--encode-batch", type=int, default=8)
    p.add_argument("--frame-batch", type=int, default=32)
    p.add_argument("--decode-chunk", type=int, default=8)
    p.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    p.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("qualitative", help="Step 5: qualitative frames and residuals")
    p.add_argument("--codecs", default=",".join(CODECS))
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--force", action="store_true")

    sub.add_parser("summarize", help="Build summary_table.json and print tables")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    root = Path(args.root)
    external = resolve_external(root, args.clevrer_root)

    if args.command == "calibrate":
        from .calibration import run_calibration

        run_calibration(
            root, external=external, device=args.device,
            codecs=_split_list(args.codecs),
            micro_batch_override=args.micro_batch,
            psnr_guard_db=args.psnr_guard_db, seed=SEED,
            force=args.force)
    elif args.command == "latency":
        from .latency import run_latency

        run_latency(
            root, external=external, device=args.device,
            codecs=_split_list(args.codecs), warmup=args.warmup,
            repeats=args.repeats,
            batch_sizes=[int(item) for item in _split_list(args.batch_sizes)],
            micro_batch_override=args.micro_batch, seed=SEED,
            force=args.force)
    elif args.command == "rollout":
        from .rollout import run_rollout

        run_rollout(
            root, external=external, device=args.device,
            codecs=_split_list(args.codecs),
            methods=_split_list(args.methods), batch=args.batch,
            micro_batch_override=args.micro_batch,
            encode_batch=args.encode_batch, frame_batch=args.frame_batch,
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed, seed=SEED,
            force=args.force)
    elif args.command == "handoff":
        from .handoff import run_handoff

        run_handoff(
            root, external=external, device=args.device,
            methods=_split_list(args.methods),
            givers=_split_list(args.givers),
            receivers=_split_list(args.receivers), batch=args.batch,
            micro_batch_override=args.micro_batch,
            encode_batch=args.encode_batch, frame_batch=args.frame_batch,
            decode_chunk=args.decode_chunk,
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed, seed=SEED,
            force=args.force)
    elif args.command == "qualitative":
        from .qualitative import run_qualitative

        run_qualitative(
            root, external=external, device=args.device,
            codecs=_split_list(args.codecs),
            methods=_split_list(args.methods), seed=SEED,
            force=args.force)
    elif args.command == "summarize":
        from .summary import build_summary_table

        build_summary_table(root, seed=SEED, print_tables=True)
    else:
        raise SystemExit(f"unknown command {args.command!r}")


if __name__ == "__main__":
    main()
