# Push-T action-conditioned validation

This pipeline provides the action-conditioned Push-T external validation
for DINOv2-S and SigLIP2-L. It follows the DINO-WM protocol with a
deterministic 256-episode held-out split carved from the `pusht_noise`
training pool, frameskip 5, 8-frame training clips, and 13-frame validation
windows for 5-step and 10-step rollouts. All runs use seed `20261203`.

## Entry point

```bash
python scripts/run_pusht.py --help
```

Global options:

* `--root PATH`: working root for `artifacts_pusht/` and `runs_pusht/`
  (default: repository root or `$LATENTDYNAMICS_ROOT`).
* `--pusht-root PATH`: extracted Push-T data root (default: `$PUSHT_ROOT` or
  `<repo>/data/pusht_noise`).
* `--device cuda|cpu` (default `cuda`).

See `docs/assets.md` for the expected Push-T directory layout and the shared
codec/encoder asset environment variables.

## Stages

```bash
# 0. Data audit, deterministic split/plan locks, D0 audit, segmentation check.
python scripts/run_pusht.py phase0

# 1. Train action-conditioned F0 predictors (both codecs, seed 20261203).
python scripts/run_pusht.py f0 --codecs dinov2s,siglip2l --seed 20261203

# 2. Fine-tune D1 (L1) and D2 (L1 + idempotence) decoders.
python scripts/run_pusht.py decoders --codecs dinov2s,siglip2l --seed 20261203

# 3. Same-model 5-step and 10-step rollouts.
python scripts/run_pusht.py rollout \
  --arms latent,pixel_d0,pixel_d1,pixel_d2 --seed 20261203

# 4. Bilateral / zero-shot handoff protocols.
python scripts/run_pusht.py handoff \
  --protocols p1_d0,p1_d1,p1_d2,p2_d2,p3_d1 --seed 20261203

# 5. Qualitative frame exports.
python scripts/run_pusht.py qualitative --seed 20261203

# 6. Collect key metrics into artifacts_pusht/summary_report.json.
python scripts/summarize_pusht.py
```

Protocol names: `p1_d0` (giver D0, receiver D0), `p1_d1` (giver D1, receiver
D0), `p1_d2` (giver D2, receiver D0), `p2_d2` (both D2) and `p3_d1` (both
D1). Arms: `latent`, `pixel_d0`, `pixel_d1`, `pixel_d2`.

## Outputs

```text
artifacts_pusht/
  audit/
  f_nmse/<codec>/seed-20261203/
  decoder_recon/<codec>/seed-20261203/
  decoder_idem/<codec>/seed-20261203/
  rollout/<arm>/<codec>/seed-20261203/metrics_{5,10}step.json
  handoff/<protocol>/summary_{5,10}step.json
  qualitative/
  summary_report.json
runs_pusht/
```

All outputs are git-ignored. `scripts/summarize_pusht.py` reads
`artifacts_pusht/` relative to the repository root and writes
`artifacts_pusht/summary_report.json` with compact console tables.

This validation uses a single seed (`20261203`) and two codecs by design; the
main CLEVRER experiments provide the three-codec, three-seed evidence.
