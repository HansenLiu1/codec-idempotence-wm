"""Aggregate formal D0/D1/D2 with TT-Pixel/TT-Latent into summary tables."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Mapping

from .config import (
    CLIPS,
    CODECS,
    ENTRY_MASKED,
    HANDOFF_METHODS,
    METHODS,
    PLAN_SHA256,
    SEED,
    VIDEOS,
    calibration_path,
    formal_artifacts,
    latency_path,
    rollout_metrics_path,
    summary_table_path,
    ttproj_artifacts,
)


def _read(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _stat(entry: Mapping[str, Any], key: str) -> float | None:
    payload = entry.get(key)
    if isinstance(payload, Mapping):
        value = payload.get("value")
        return float(value) if value is not None else None
    if payload is None:
        return None
    return float(payload)


def aggregate_handoff_dir(pair_dir: Path, *, seed: int = SEED) -> dict[str, Any]:
    pair_dir = Path(pair_dir)
    pairs: dict[str, dict[str, Any]] = {}
    for giver in CODECS:
        for receiver in CODECS:
            key = f"{giver}__to__{receiver}"
            path = pair_dir / key / f"seed-{seed}" / "metrics.json"
            data = _read(path)
            data_block = data.get("data") or {}
            if "plan_sha256" in data_block and data_block["plan_sha256"] != PLAN_SHA256:
                raise RuntimeError(
                    f"{path}: plan_sha256 {data_block['plan_sha256']} != locked")
            overall = data["comparison"]["cross_over_self"]["overall"]
            cross_overall = data["conditions"]["cross"]["summary"]["overall"]
            self_overall = data["conditions"]["self"]["matched"]["overall"]
            pairs[key] = {
                "giver": giver,
                "receiver": receiver,
                "cross_over_self": float(overall["latent_mse_ratio"]),
                "nmse_ratio": float(overall["nmse_ratio"]),
                "delta_psnr_db": float(overall["psnr_delta"]),
                "cross_mse_over_copy": float(overall["mse_over_copy"]),
                "self_mse_over_copy": float(overall["self_mse_over_copy"]),
                "cross_latent_mse": _stat(cross_overall, "latent_mse"),
                "self_latent_mse": _stat(self_overall, "latent_mse"),
                "cross_psnr": _stat(cross_overall, "psnr"),
                "self_psnr": _stat(self_overall, "psnr"),
            }
    if len(pairs) != 9:
        raise RuntimeError(f"{pair_dir}: expected 9 pairs, got {len(pairs)}")
    all_values = [item["cross_over_self"] for item in pairs.values()]
    off = [item for item in pairs.values()
           if item["giver"] != item["receiver"]]
    below_all = sum(1 for value in all_values if value < 1.0)
    below_off = sum(1 for item in off if item["cross_over_self"] < 1.0)
    aggregate = {
        "all_9": {
            "cross_over_self_mean": float(statistics.mean(all_values)),
            "pairs_below_one": int(below_all),
            "pairs_total": 9,
            "pairs_below_one_label": f"{below_all}/9",
        },
        "off_diag_6": {
            "cross_over_self_mean": float(statistics.mean(
                item["cross_over_self"] for item in off)),
            "delta_psnr_db_mean": float(statistics.mean(
                item["delta_psnr_db"] for item in off)),
            "cross_mse_over_copy_mean": float(statistics.mean(
                item["cross_mse_over_copy"] for item in off)),
            "self_mse_over_copy_mean": float(statistics.mean(
                item["self_mse_over_copy"] for item in off)),
            "pairs_below_one": int(below_off),
            "pairs_total": 6,
        },
        "key_pairs": {
            "dinov2s__to__siglip2l": dict(pairs["dinov2s__to__siglip2l"]),
            "dinov3l__to__siglip2l": dict(pairs["dinov3l__to__siglip2l"]),
        },
        "pairs": pairs,
    }
    return aggregate


def _formal_rollout_rows(root: Path, seed: int) -> dict[str, dict[str, Any]]:
    """Return per-codec rollout metrics for D0, D1 and D2.

    D0 comes from the standalone rollout_pixel artifact.  D1 and D2
    same-model five-step pixel rollouts are exactly the receiver self
    conditions of the formal handoff runs P3[D1] and P2[D2].
    """
    artifacts = formal_artifacts(root)
    rows: dict[str, dict[str, dict[str, Any]]] = {
        "D0": {}, "D1": {}, "D2": {},
    }
    for codec in CODECS:
        d0 = _read(artifacts / "rollout_pixel" / codec
                   / f"seed-{seed}" / "metrics.json")
        if d0["data"]["plan_sha256"] != PLAN_SHA256:
            raise RuntimeError("formal D0 rollout plan mismatch")
        rows["D0"][codec] = d0["summary"]["overall"]

        d1 = _read(artifacts / "handoff" / "p3_a0"
                   / f"{codec}__to__{codec}" / f"seed-{seed}" / "metrics.json")
        if d1["data"]["plan_sha256"] != PLAN_SHA256:
            raise RuntimeError("formal D1 self plan mismatch")
        rows["D1"][codec] = d1["conditions"]["self"]["summary"]["overall"]

        d2 = _read(artifacts / "handoff" / "p2_a1"
                   / f"{codec}__to__{codec}" / f"seed-{seed}" / "metrics.json")
        if d2["data"]["plan_sha256"] != PLAN_SHA256:
            raise RuntimeError("formal D2 self plan mismatch")
        rows["D2"][codec] = d2["conditions"]["self"]["summary"]["overall"]
    return rows


def _tt_rollout_rows(root: Path, seed: int
                     ) -> dict[str, dict[str, dict[str, Any]]]:
    rows: dict[str, dict[str, dict[str, Any]]] = {
        "TT-Pixel": {}, "TT-Latent": {},
    }
    mapping = {"TT-Pixel": "tt_pixel", "TT-Latent": "tt_latent"}
    for label, method in mapping.items():
        for codec in CODECS:
            metrics = _read(rollout_metrics_path(
                root, method, codec, seed))
            if metrics["data"]["plan_sha256"] != PLAN_SHA256:
                raise RuntimeError(f"TT rollout plan mismatch: {method}/{codec}")
            rows[label][codec] = metrics["summary"]["overall"]
    return rows


def _row_from_overall(overall_by_codec: Mapping[str, Mapping[str, Any]],
                      *, source: str, row_label: str,
                      latency_by_codec: Mapping[str, Mapping[str, Any]] | None
                      ) -> dict[str, Any]:
    nmse = {codec: _stat(overall_by_codec[codec], "nmse")
            for codec in CODECS}
    psnr = {codec: _stat(overall_by_codec[codec], "psnr")
            for codec in CODECS}
    feedback_ratio = {codec: _stat(overall_by_codec[codec], "feedback_ratio")
                      for codec in CODECS}
    feedback_cos = {codec: _stat(overall_by_codec[codec], "feedback_cos")
                    for codec in CODECS}
    latent_median = {codec: _stat(overall_by_codec[codec], "latent_mse")
                     for codec in CODECS}
    copy_median = {codec: _stat(overall_by_codec[codec], "copy_latent_mse")
                   for codec in CODECS}
    mse_over_copy = {
        codec: (float(latent_median[codec]) / float(copy_median[codec])
                if latent_median[codec] is not None
                and copy_median[codec] else None)
        for codec in CODECS
    }
    mse_copy_ratio_median = {
        codec: _stat(overall_by_codec[codec], "mse_copy_ratio")
        for codec in CODECS
    }
    residual_median = {
        codec: _stat(overall_by_codec[codec], "projection_residual")
        for codec in CODECS
    }
    mean_feedback_rho = float(statistics.mean(
        float(feedback_ratio[codec]) for codec in CODECS
        if feedback_ratio[codec] is not None))

    latency_ms: dict[str, float] = {}
    latency_bs16: dict[str, float] = {}
    overhead: dict[str, float] = {}
    if latency_by_codec is not None:
        for codec in CODECS:
            entry = latency_by_codec.get(codec)
            if not isinstance(entry, Mapping):
                continue
            if "bs1" in entry:
                latency_ms[codec] = float(
                    entry["bs1"]["ms_per_frame_median"])
            if "bs16" in entry:
                latency_bs16[codec] = float(
                    entry["bs16"]["ms_per_frame_median"])
            overhead_map = entry.get("overhead_vs_d2") or {}
            if "bs1" in overhead_map:
                overhead[codec] = float(overhead_map["bs1"])
    mean_latency = (float(statistics.mean(latency_ms.values()))
                    if latency_ms else None)
    mean_overhead = (float(statistics.mean(overhead.values()))
                     if overhead else None)

    return {
        "row": row_label,
        "source": source,
        "nmse": nmse,
        "nmse_dinov2s": nmse["dinov2s"],
        "nmse_dinov3l": nmse["dinov3l"],
        "nmse_siglip2l": nmse["siglip2l"],
        "mean_feedback_rho": mean_feedback_rho,
        "bs1_latency_ms": mean_latency,
        "overhead_x": mean_overhead,
        "details": {
            "psnr": psnr,
            "feedback_ratio": feedback_ratio,
            "feedback_cos": feedback_cos,
            "mse_over_copy_ratio_of_medians": mse_over_copy,
            "mse_copy_ratio_median": mse_copy_ratio_median,
            "projection_residual_median": residual_median,
            "latency_bs1_ms_by_codec": latency_ms,
            "latency_bs16_ms_by_codec": latency_bs16,
            "overhead_vs_d2_by_codec": overhead,
        },
    }


def build_summary_table(root: Path, *, seed: int = SEED,
                        print_tables: bool = True) -> dict[str, Any]:
    root = Path(root)
    formal_rows = _formal_rollout_rows(root, seed)
    tt_rows = _tt_rollout_rows(root, seed)
    latency = _read(latency_path(root))
    calibration = _read(calibration_path(root))

    latency_ops = {
        "D0": "D0",
        "D1": "D1",
        "D2": "D2",
        "TT-Pixel": "TT-Pixel",
        "TT-Latent": "TT-Latent",
    }
    table1_rows: dict[str, dict[str, Any]] = {}
    source_descriptions = {
        "D0": "artifacts/rollout_pixel (original D0 decoder, self rollout)",
        "D1": "artifacts/handoff/p3_a0 self condition (D1 decoder)",
        "D2": "artifacts/handoff/p2_a1 self condition (D2 decoder)",
        "TT-Pixel": "artifacts_ttproj/rollout/tt_pixel",
        "TT-Latent": "artifacts_ttproj/rollout/tt_latent",
    }
    for label in ("D0", "D1", "D2", "TT-Pixel", "TT-Latent"):
        overall = (formal_rows[label] if label in formal_rows
                   else tt_rows[label])
        op_latency = {
            codec: latency["operators"][latency_ops[label]][codec]
            for codec in CODECS
            if latency_ops[label] in latency["operators"]
            and codec in latency["operators"][latency_ops[label]]
        }
        table1_rows[label] = _row_from_overall(
            overall, source=source_descriptions[label], row_label=label,
            latency_by_codec=op_latency)

    artifacts = formal_artifacts(root)
    handoff_dirs = {
        "P1[D0]": artifacts / "handoff" / "p1_old",
        "P1[D1]": artifacts / "handoff" / "p1_a0",
        "P1[D2]": artifacts / "handoff" / "p1_a1",
        "P1[TT-Pixel]": ttproj_artifacts(root) / "handoff"
        / HANDOFF_METHODS["tt_pixel"],
        "P1[TT-Latent]": ttproj_artifacts(root) / "handoff"
        / HANDOFF_METHODS["tt_latent"],
    }
    table2_rows: dict[str, dict[str, Any]] = {}
    for label, directory in handoff_dirs.items():
        aggregate = aggregate_handoff_dir(directory, seed=seed)
        table2_rows[label] = {
            "row": label,
            "source": str(directory),
            "all_9_cross_over_self": aggregate["all_9"]["cross_over_self_mean"],
            "off_diag_6_cross_over_self": aggregate["off_diag_6"][
                "cross_over_self_mean"],
            "pairs_below_one": aggregate["all_9"]["pairs_below_one_label"],
            "pairs_below_one_count": aggregate["all_9"]["pairs_below_one"],
            "pairs_total": 9,
            "off_diag_delta_psnr_db": aggregate["off_diag_6"][
                "delta_psnr_db_mean"],
            "off_diag_cross_mse_over_copy": aggregate["off_diag_6"][
                "cross_mse_over_copy_mean"],
            "off_diag_self_mse_over_copy": aggregate["off_diag_6"][
                "self_mse_over_copy_mean"],
            "key_pair_dinov2s_to_siglip2l": aggregate["key_pairs"][
                "dinov2s__to__siglip2l"],
            "key_pair_dinov3l_to_siglip2l": aggregate["key_pairs"][
                "dinov3l__to__siglip2l"],
            "pairs": aggregate["pairs"],
        }

    payload = {
        "schema_version": 1,
        "experiment": "ttproj_summary_table",
        "seed": int(seed),
        "metadata": {
            "plan_sha256": PLAN_SHA256,
            "clips": CLIPS,
            "videos": VIDEOS,
            "entry_masked": ENTRY_MASKED,
            "calibration": {
                "locked": calibration.get("locked"),
                "psnr_guard_db": calibration.get("psnr_guard_db"),
                "selection_rule": calibration.get("selection_rule"),
            },
            "definitions": {
                "table1_nmse": "overall video-level median NMSE (5 steps, entry mask)",
                "table1_mean_feedback_rho": (
                    "mean over three codecs of median feedback_ratio "
                    "||E(x_hat)-pred|| / ||z_t - z_{t-1}||"),
                "table1_bs1_latency_ms": (
                    "mean over three codecs of BS=1 median ms/frame for the "
                    "decode/projection operator (D0/D1/D2 1-pass decoder "
                    "forward; TT-Pixel/TT-Latent K=10 Adam from original D0)"),
                "table1_overhead_x": (
                    "mean over three codecs of operator_ms / D2_ms at BS=1"),
                "table2_all_9_cross_over_self": (
                    "mean over all 9 ordered pairs of cross/self latent MSE ratio"),
                "table2_off_diag_6_cross_over_self": (
                    "mean over the 6 heterogeneous off-diagonal pairs"),
                "table2_off_diag_delta_psnr_db": (
                    "mean over the 6 off-diagonal pairs of cross PSNR - self PSNR"),
                "table2_off_diag_cross_mse_over_copy": (
                    "mean over the 6 off-diagonal pairs of cross MSE/copy"),
                "table2_pairs_below_one": (
                    "count of all 9 ordered pairs with cross/self < 1.0"),
                "key_pairs": (
                    "per-pair cross/self, delta PSNR, cross and self MSE/copy"),
            },
            "sources": {
                "formal_artifacts": str(formal_artifacts(root)),
                "ttproj_artifacts": str(ttproj_artifacts(root)),
                "latency": str(latency_path(root)),
                "calibration": str(calibration_path(root)),
            },
        },
        "table1": {
            "columns": [
                "DINOv2-S NMSE", "DINOv3-L NMSE", "SigLIP2-L NMSE",
                "Mean Feedback rho", "BS=1 Latency (ms)", "Overhead (x)",
            ],
            "rows": table1_rows,
        },
        "table2": {
            "columns": [
                "ALL-9 cross/self", "OFF-DIAG-6 cross/self", "Pairs < 1",
                "OFF-DIAG DeltaPSNR (dB)", "OFF-DIAG cross MSE/copy",
                "DINOv2-S->SigLIP2-L cross/self", "DINOv2-S->SigLIP2-L DeltaPSNR",
                "DINOv3-L->SigLIP2-L cross/self", "DINOv3-L->SigLIP2-L DeltaPSNR",
            ],
            "rows": table2_rows,
        },
    }
    write_json_file(summary_table_path(root), payload)
    if print_tables:
        print_summary(payload)
    return payload


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def print_summary(payload: Mapping[str, Any]) -> None:
    rows1 = payload["table1"]["rows"]
    print("\n=== Table 1: same-model 5-step pixel rollout + latency ===")
    header = (f"{'Method':<11} {'DINOv2-S':>10} {'DINOv3-L':>10} "
              f"{'SigLIP2-L':>10} {'MeanRho':>9} {'BS1 ms':>9} {'Overhead':>9}")
    print(header)
    print("-" * len(header))
    for label in ("D0", "D1", "D2", "TT-Pixel", "TT-Latent"):
        row = rows1[label]
        print(f"{label:<11} "
              f"{_fmt(row['nmse_dinov2s'], 4):>10} "
              f"{_fmt(row['nmse_dinov3l'], 4):>10} "
              f"{_fmt(row['nmse_siglip2l'], 4):>10} "
              f"{_fmt(row['mean_feedback_rho'], 4):>9} "
              f"{_fmt(row['bs1_latency_ms'], 3):>9} "
              f"{_fmt(row['overhead_x'], 2):>9}")
    print("\nNote: MeanRho = mean over codecs of median feedback_ratio; "
          "BS1 latency = mean over codecs of per-frame operator latency.")

    rows2 = payload["table2"]["rows"]
    print("\n=== Table 2: zero-shot cross-encoder P1 (3x3 grid) ===")
    header2 = (f"{'Protocol':<12} {'ALL-9':>8} {'OFF-DIAG-6':>10} "
               f"{'Pairs<1':>8} {'dPSNR':>8} {'X-MSE/copy':>10} "
               f"{'D2S->S2L':>9} {'dPSNR':>7} {'D3L->S2L':>9} {'dPSNR':>7}")
    print(header2)
    print("-" * len(header2))
    for label in ("P1[D0]", "P1[D1]", "P1[D2]",
                  "P1[TT-Pixel]", "P1[TT-Latent]"):
        row = rows2[label]
        k1 = row["key_pair_dinov2s_to_siglip2l"]
        k2 = row["key_pair_dinov3l_to_siglip2l"]
        print(f"{label:<12} "
              f"{_fmt(row['all_9_cross_over_self'], 4):>8} "
              f"{_fmt(row['off_diag_6_cross_over_self'], 4):>10} "
              f"{row['pairs_below_one']:>8} "
              f"{_fmt(row['off_diag_delta_psnr_db'], 2):>8} "
              f"{_fmt(row['off_diag_cross_mse_over_copy'], 2):>10} "
              f"{_fmt(k1['cross_over_self'], 4):>9} "
              f"{_fmt(k1['delta_psnr_db'], 2):>7} "
              f"{_fmt(k2['cross_over_self'], 4):>9} "
              f"{_fmt(k2['delta_psnr_db'], 2):>7}")
    print("\nKey-pair details:")
    for label in ("P1[D0]", "P1[D1]", "P1[D2]",
                  "P1[TT-Pixel]", "P1[TT-Latent]"):
        row = rows2[label]
        for name in ("key_pair_dinov2s_to_siglip2l",
                     "key_pair_dinov3l_to_siglip2l"):
            item = row[name]
            print(f"  {label:<12} {item['giver']}->{item['receiver']}: "
                  f"cross/self={_fmt(item['cross_over_self'], 4)}, "
                  f"dPSNR={_fmt(item['delta_psnr_db'], 3)} dB, "
                  f"cross MSE/copy={_fmt(item['cross_mse_over_copy'], 3)}, "
                  f"self MSE/copy={_fmt(item['self_mse_over_copy'], 3)}")


def write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    from .config import DEFAULT_ROOT

    parser = argparse.ArgumentParser(
        prog="summarize_ttproj.py",
        description="Build TT-projection summary tables from artifacts")
    parser.add_argument(
        "--root", default=str(DEFAULT_ROOT),
        help="working root containing artifacts/ and artifacts_ttproj/ "
             "(default: repository root)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    payload = build_summary_table(Path(args.root), seed=args.seed,
                                  print_tables=True)
    print(f"\nwrote {summary_table_path(Path(args.root))}")
    print(f"table rows: {len(payload['table1']['rows'])} / "
          f"{len(payload['table2']['rows'])}")


if __name__ == "__main__":
    main()


__all__ = [
    "aggregate_handoff_dir",
    "build_summary_table",
    "print_summary",
]
