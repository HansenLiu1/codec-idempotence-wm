#!/usr/bin/env python
"""Collect key Push-T results from artifacts_pusht into one report JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts_pusht"


def read(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def val(entry, *keys):
    current = entry
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def main() -> None:
    report = {"audit": read(ARTIFACTS / "audit" / "summary.json")}
    report["f0"] = {}
    report["decoders"] = {}
    report["rollout"] = {}
    report["handoff"] = {}
    for codec in ("dinov2s", "siglip2l"):
        base = ARTIFACTS / "f_nmse" / codec / "seed-20261203"
        ev = read(base / "eval_single_step.json")
        if ev:
            report["f0"][codec] = {
                "gates": ev.get("gates"),
                "true_overall": val(ev, "true_actions", "overall"),
                "true_aggregate": val(ev, "true_actions", "aggregate"),
                "shuffled_overall": val(ev, "shuffled_actions", "overall"),
            }
        for directory, arm in (("decoder_recon", "D1"),
                               ("decoder_idem", "D2")):
            m = read(ARTIFACTS / directory / codec / "seed-20261203" /
                     "metrics.json")
            if m:
                report["decoders"][f"{codec}:{arm}"] = m.get("final")
        for arm in ("latent", "pixel_d0", "pixel_d1", "pixel_d2"):
            for horizon in (5, 10):
                m = read(ARTIFACTS / "rollout" / arm / codec /
                         "seed-20261203" / f"metrics_{horizon}step.json")
                if m:
                    report["rollout"][f"{codec}:{arm}:{horizon}"] = {
                        "overall": val(m, "summary", "overall"),
                        "steps": val(m, "summary", "steps"),
                    }
    for protocol in ("p1_d0", "p1_d1", "p1_d2", "p2_d2", "p3_d1"):
        report["handoff"][protocol] = {}
        for horizon in (5, 10):
            s = read(ARTIFACTS / "handoff" / protocol /
                     f"summary_{horizon}step.json")
            if s:
                report["handoff"][protocol][str(horizon)] = {
                    "ALL_4": s.get("ALL_4"),
                    "OFF_DIAG_2": s.get("OFF_DIAG_2"),
                    "pairs": s.get("pairs"),
                }
    report["qualitative"] = read(ARTIFACTS / "qualitative" / "summary.json")
    out = ARTIFACTS / "summary_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")

    # Compact console summary.
    print("\n== F0 gates ==")
    for codec, item in report["f0"].items():
        g = item.get("gates", {})
        print(codec, "gate1:", g.get("gate1_single_step_accuracy"),
              "\n  gate2:", g.get("gate2_action_sensitivity"))
    print("\n== Decoders ==")
    for key, item in report["decoders"].items():
        if item:
            print(key, "L1", round(item["val"]["l1"], 5),
                  "PSNR", round(item["val"]["psnr"], 2),
                  "R", round(item["val"]["idem"], 5),
                  "Drift10", round(item["drift10"], 3),
                  "Cos10", round(item["cos10"], 3))
    print("\n== Rollout overall ==")
    for key, item in report["rollout"].items():
        o = item["overall"]
        print(key,
              "NMSE", round(val(o, "nmse", "value"), 4),
              "MSE/copy", round(o.get("mse_over_copy"), 3)
              if o.get("mse_over_copy") is not None else None,
              "PSNR", round(val(o, "psnr", "value"), 2),
              "IoU", round(val(o, "tblock_iou", "value"), 3))
    print("\n== Handoff OFF_DIAG_2 ==")
    keys = ("cross_over_self_latent_mse", "psnr_delta",
            "cross_mse_over_copy", "self_mse_over_copy",
            "tblock_iou_cross", "tblock_centroid_err_cross")
    for protocol, horizons in report["handoff"].items():
        for h, payload in horizons.items():
            off = payload.get("OFF_DIAG_2") or {}
            row = {k: (off.get(k, {}).get("value")
                       if isinstance(off.get(k), dict) else None)
                   for k in keys}
            print(protocol, h, row)


if __name__ == "__main__":
    main()
