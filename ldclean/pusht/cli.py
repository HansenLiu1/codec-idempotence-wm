"""Command-line entry point for the Push-T clean-room pipeline."""

from __future__ import annotations

import argparse
from typing import Any

from .config import CODECS, PROTOCOLS, SEED


def _split_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pusht.py", description="Push-T clean-room pipeline")
    parser.add_argument("--root", default=None,
                        help="working root for artifacts_pusht/ and runs_pusht/ "
                             "(default: repository root)")
    parser.add_argument("--pusht-root", default=None,
                        help="extracted Push-T data root (default: $PUSHT_ROOT "
                             "or <repo>/data/pusht_noise)")
    parser.add_argument("--device", default="cuda")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("phase0", help="data audit, split locks, D0 audit, seg check")

    p_f0 = sub.add_parser("f0", help="train action-conditioned F0")
    p_f0.add_argument("--codecs", default=",".join(CODECS))
    p_f0.add_argument("--seed", type=int, default=SEED)

    p_dec = sub.add_parser("decoders", help="train D1/D2 decoders")
    p_dec.add_argument("--codecs", default=",".join(CODECS))
    p_dec.add_argument("--seed", type=int, default=SEED)

    p_roll = sub.add_parser("rollout", help="same-model 5/10-step rollouts")
    p_roll.add_argument("--codecs", default=",".join(CODECS))
    p_roll.add_argument(
        "--arms", default="latent,pixel_d0,pixel_d1,pixel_d2")
    p_roll.add_argument("--seed", type=int, default=SEED)

    p_hand = sub.add_parser("handoff", help="2x2 cross-encoder handoff")
    p_hand.add_argument("--protocols", default=",".join(PROTOCOLS))
    p_hand.add_argument("--seed", type=int, default=SEED)

    p_qual = sub.add_parser("qualitative", help="export qualitative frames")
    p_qual.add_argument("--seed", type=int, default=SEED)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    common = {"root": args.root, "pusht_root": args.pusht_root,
              "device": args.device}
    if args.command == "phase0":
        from .phase0 import run_phase0
        run_phase0(**common)
    elif args.command == "f0":
        from .train_f0 import run_f0
        run_f0(codecs=_split_list(args.codecs) or list(CODECS),
               seed=args.seed, **common)
    elif args.command == "decoders":
        from .train_decoders import run_decoders
        run_decoders(codecs=_split_list(args.codecs) or list(CODECS),
                     seed=args.seed, **common)
    elif args.command == "rollout":
        from .phase3 import run_rollout
        run_rollout(codecs=_split_list(args.codecs) or list(CODECS),
                    arms=_split_list(args.arms), seed=args.seed, **common)
    elif args.command == "handoff":
        from .phase3 import run_handoff
        run_handoff(protocols=_split_list(args.protocols), seed=args.seed,
                    **common)
    elif args.command == "qualitative":
        from .phase3 import run_qualitative
        run_qualitative(seed=args.seed, **common)
    else:
        raise SystemExit(f"unknown command {args.command!r}")


if __name__ == "__main__":
    main()
