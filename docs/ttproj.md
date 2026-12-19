# CLEVRER inference-time idempotence projections (TT-Pixel / TT-Latent)

This pipeline benchmarks two **training-free inference-time** projection
operators used to enforce codec idempotence at decode time:

* **TT-Pixel**: optimize the decoded pixel tensor directly with normalized
  $L_1$ anchoring to the initial D0 output and the latent round-trip term;
* **TT-Latent**: optimize a latent preimage inside frozen D0 with a
  straight-through clamp and the latent round-trip term.

Both start from the frozen pretrained decoder D0 and run $K = 10$ Adam steps
per decoded frame. Learning rates and micro-batch sizes are locked per codec
on a 16-clip calibration subset before full evaluation. The fixed evaluation
plan is the first 256 clean CLEVRER validation clips (stride 4, size 256,
seed `20261203`) with a locked plan digest.

## Entry point

```bash
python scripts/run_ttproj.py --help
```

Global options:

* `--root PATH`: working root containing `artifacts/` and `artifacts_ttproj/`
  (default: repository root, or `$LATENTDYNAMICS_ROOT`).
* `--clevrer-root PATH`: override `CLEVRER_ROOT`.
* `--device cuda|cpu` (default `cuda`).

Environment variables are documented in `docs/assets.md`.

## Stage order

Run the stages in the following order from the repository root:

```bash
# 1. Calibrate lr and micro-batch on 16 clips; locks K=10 hyperparameters.
python scripts/run_ttproj.py calibrate

# 2. Measure per-frame decoding latency at batch sizes 1 and 16.
python scripts/run_ttproj.py latency

# 3. Same-model 5-step pixel-feedback rollouts for TT-Pixel and TT-Latent.
python scripts/run_ttproj.py rollout

# 4. Full 3x3 fixed-receiver P1 handoff: giver uses TT, receiver keeps D0.
python scripts/run_ttproj.py handoff

# 5. Optional qualitative frames and residual exports.
python scripts/run_ttproj.py qualitative

# 6. Aggregate D0/D1/D2 and TT rows into summary_table.json.
python scripts/run_ttproj.py summarize
```

Each stage accepts `--codecs` / `--methods` filters where applicable and
`--force` to overwrite existing outputs. `rollout` and `handoff` also accept
batch, micro-batch, encode/decode batch and bootstrap options; see
`--help` for the full list. In `calibration`, full **D2** statistics are
included when the formal D2 checkpoint is present; otherwise the stage warns
and proceeds with D0/TT calibration.

## Prerequisites

The formal CLEVRER artifacts must exist under `artifacts/` (produced by the
main pipeline):

* `calibration`: frozen codec assets and CLEVRER validation data; optionally
  `artifacts/decoder_idem/<codec>/seed-20261203/final.pt` and its
  `metrics.json` for D2 reference statistics.
* `latency`: `artifacts/decoder_recon/.../final.pt` and
  `artifacts/decoder_idem/.../final.pt` for D1/D2 latency baselines.
* `rollout` and `handoff`: `artifacts/f_nmse/<codec>/seed-20261203/final.pt`
  for the three codecs, plus the calibration lock.
* `summarize`: `artifacts/rollout_pixel`, `artifacts/handoff/{p1_old,p1_a0,p1_a1}`
  for D0/D1/D2 rows, all TT outputs, `latency.json`, and
  `calibration_16clips.json`.

Codec names are `dinov2s`, `dinov3l`, `siglip2l`; methods are `tt_pixel` and
`tt_latent`.

## Outputs

All outputs are git-ignored:

```text
artifacts_ttproj/
  calibration_16clips.json
  latency.json
  rollout/<method>/<codec>/seed-20261203/metrics.json
  handoff/p1_tt_pixel/<giver>__to__<receiver>/seed-20261203/metrics.json
  handoff/p1_tt_latent/<giver>__to__<receiver>/seed-20261203/metrics.json
  handoff/p1_tt_pixel/summary.json
  handoff/p1_tt_latent/summary.json
  qualitative/
  summary_table.json
runs_ttproj/
  calibration_state.json
```

The handoff grid includes all ordered pairs (including diagonal self pairs).
`artifacts_ttproj/summary_table.json` collects both the same-model rollout
table (D0, D1, D2, TT-Pixel, TT-Latent) and the P1 cross-encoder table.
