# Codec Idempotence for Pixel-Interfaced Latent World Models

Code and documentation for the paper **“Codec Idempotence Stabilizes
Pixel-Feedback Rollouts and Zero-Shot Cross-Encoder Handoff in Latent World
Models.”**

The central idea is codec idempotence, $E(D(z)) \approx z$: keeping a latent
world model's visual encoder $E$ and dynamics predictor $F_0$ strictly frozen
and lightly calibrating only the decoder $D$ with pixel $L_1$ anchoring plus a
normalized idempotence regularizer,
$R(z) = \|E(D(z)) - z\|_2^2 / \|z\|_2^2$, stabilizes pixel-feedback rollouts
and enables zero-shot handoff to unseen heterogeneous encoders.

This repository contains the complete implementation used for the clean-room
experiments. It does **not** redistribute datasets, third-party source code,
pretrained codecs, or model weights; see [`docs/assets.md`](docs/assets.md)
for how to obtain them and place them on disk.

## What is included

Three experiment pipelines share the same codec and evaluation code:

1. **CLEVRER main study** (`main.py`, `ldclean/`): frozen RAEv2 codecs
   (DINOv2-S, DINOv3-L, SigLIP2-L), predictor arms F0–F6, decoder arms
   D0–D4, single-step evaluation, latent and pixel rollouts, gradient/geometry
   probes, cross-encoder handoff protocols P1/P2/P3, and robustness audits.
2. **Training-free inference-time projections** (`scripts/run_ttproj.py`):
   TT-Pixel and TT-Latent projection baselines on CLEVRER with calibration,
   latency, rollout, handoff, qualitative frames and summary tables.
3. **Push-T external validation** (`scripts/run_pusht.py`): action-conditioned
   DINOv2-S / SigLIP2-L pipeline with F0 training, D1/D2 decoder fine-tuning,
   5/10-step rollouts, cross-encoder handoff and qualitative exports.

## Repository layout

```text
.
├── main.py                    # CLEVRER experiment runner (self-check + planner + executor)
├── configs/
│   ├── catalog.yaml           # assets, artifacts, experiments and prerequisites
│   ├── run.yaml               # example launch (F0 NMSE predictors, 3 codecs x 3 seeds)
│   └── run.formal-*.yaml      # formal training / evaluation / handoff configs
├── ldclean/
│   ├── config.py, catalog.py, artifacts.py, checks.py, planner.py, runner.py, ...
│   ├── codecs/                # frozen RAEv2 codec adapter
│   ├── data/                  # CLEVRER access, event filter v2, clip plans
│   ├── experiments/           # one runner per experiment / arm
│   ├── models/                # frame-causal Transformer predictor
│   ├── training/              # latent/decoder/perceptual training utilities
│   ├── eval/                  # rollout metrics, kinematics, feature distances
│   ├── ttproj/                # TT-Pixel / TT-Latent pipeline
│   └── pusht/                 # Push-T pipeline
├── scripts/
│   ├── run_ttproj.py, summarize_ttproj.py
│   └── run_pusht.py, summarize_pusht.py
├── docs/
│   ├── assets.md              # external assets: sources, layout, environment variables
│   ├── schema.md              # config, catalog, artifact and record formats
│   ├── experiments.md         # experiment inventory and evaluation protocol
│   ├── training-arms.md       # F0–F6, D0–D4, P1–P3 definitions and recipes
│   ├── downstream-a-pipeline.md
│   ├── ttproj.md
│   └── pusht.md
└── tests/                     # CPU-only unit tests (no assets or GPU required)
```

## Installation

Requirements: Python >= 3.10 and the packages in `requirements.txt`
(PyTorch >= 2.6, NumPy >= 2.0, Transformers >= 4.57, OpenCV, SciPy, Pillow,
PyYAML). Real experiments require an NVIDIA GPU; the planning CLI and unit
tests run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                     # optional; enables the `ldclean` package
```

For tests:

```bash
pip install -e ".[dev]"
pytest -q
```

## External assets

Place datasets and model assets under `data/` (recommended) or override the
paths with environment variables / the `external:` block of a run YAML:

| Variable | Default | Content |
|---|---|---|
| `CLEVRER_ROOT` | `data/CLEVRER` | CLEVRER `videos/` and `annotations/` |
| `LATENTDYNAMICS_ASSETS` | `data/assets` | RAEv2 source/config, three RAEv2 codec checkpoints, DINOv2/DINOv3/SigLIP2 encoders |
| `NATURAL_VIDEOS` | `data/natural_frames.npz` | natural frames for `audit_codecs` (`.npz` or video file) |
| `PUSHT_ROOT` | `data/pusht_noise` | Push-T `train/` and `val/` splits |
| `ALEXNET_LPIPS_WEIGHTS` | `ldclean/training/weights/alexnet.pt` | frozen LPIPS AlexNet weights for D3/D4 only |

See [`docs/assets.md`](docs/assets.md) for the exact directory layout,
individual asset overrides (`RAEV2_SRC`, `DINOV2_HUB`, ...), and how to
provide the optional `alexnet.pt` checkpoint. Dataset and checkpoint licenses
are controlled by their respective owners.

## Quick start: CLEVRER main experiments

`main.py` always runs a startup self-check, builds a dependency-ordered plan,
and optionally executes the runnable jobs.

```bash
# Inspect the catalog / one experiment without touching external assets
python main.py --list
python main.py --describe f_nmse

# Plan only (does not create a run directory; reports missing assets cleanly)
python main.py --config configs/run.yaml --no-write

# Execute the selected jobs (default run.yaml selects F0 on 3 codecs x 3 seeds)
python main.py --config configs/run.yaml --execute
```

Useful options: `--run-id NAME`, `--force`, `--strict`, `--hash`,
`--fail-on-blocked`, `--json`. Exit codes and the full run-directory contract
are documented in [`docs/schema.md`](docs/schema.md).

### Experiment stages

| Stage | Experiment IDs | Purpose |
|---|---|---|
| 0 | `audit_codecs` | codec reconstruction floors, brightness bias, decoder key checks |
| 1 | `f_nmse` (F0), `f_pixel` (F1), `f_pixel_ft` (F2), `f_roundtrip` (F3), `f_roundtrip_ft` (F4), `f_nmse_ft` (F5), `f_mixed_ft` (F6) | predictor arms; F0 is the frozen base predictor |
| 2 | `eval_single_step`, `rollout_latent`, `rollout_pixel`, `probe_roundtrip`, `probe_optimize` | diagnostics and same-model rollouts |
| 3 | `decoder_recon` (D1), `decoder_idem` (D2), `decoder_perc` (D3), `decoder_perc_idem` (D4) | decoder-side arms |
| 4 | `handoff_p1_old` (P1[D0]), `handoff_p1_a0` (P1[D1]), `handoff_p1_a1` (P1[D2]), `handoff_p1_d3` (P1[D3]), `handoff_p1_d4` (P1[D4]), `handoff_p2_a1` (P2[D2]), `handoff_p2_d4` (P2[D4]), `handoff_p3_a0` (P3[D1]), `handoff_p3_d3` (P3[D3]), `robustness` | cross-encoder handoff and anti-shortcut audit |

Formal configs in `configs/`:

* `run.yaml`: example F0 training launch (3 codecs × 3 seeds).
* `run.formal-f-*.yaml`, `run.formal-d-*.yaml`: predictor and decoder
  training launches.
* `run.formal-audit-stage2.yaml`: 36 stage-2 evaluation jobs.
* `run.formal-handoff-core.yaml`: 135 core handoff jobs + 9 robustness jobs.
* `run.formal-handoff-d3d4.yaml`: 36 single-seed D3/D4 handoff pilot jobs.
* `run.smoke-*.yaml`: small smoke configs for checking the pipeline.

See [`docs/experiments.md`](docs/experiments.md) for the full inventory,
filter v2, metrics, and handoff protocols; see
[`docs/training-arms.md`](docs/training-arms.md) for F/D arm definitions and
recipes; see [`docs/downstream-a-pipeline.md`](docs/downstream-a-pipeline.md)
for the downstream formal pipeline.

Typical order: train F0 with `run.formal-f-*.yaml` (and D1–D4 with the
decoder configs), then run the stage-2 audit/evaluation config, then the
handoff configs.

## Training-free projections (CLEVRER)

Requires the main CLEVRER artifacts (F0 and D1/D2 checkpoints at seed
`20261203`; see [`docs/ttproj.md`](docs/ttproj.md)):

```bash
python scripts/run_ttproj.py calibrate
python scripts/run_ttproj.py latency
python scripts/run_ttproj.py rollout
python scripts/run_ttproj.py handoff
python scripts/run_ttproj.py qualitative
python scripts/run_ttproj.py summarize
```

Outputs live in `artifacts_ttproj/` and `runs_ttproj/`.

## Push-T external validation

Requires the `pusht_noise` dataset (`PUSHT_ROOT`) and the same codec assets:

```bash
python scripts/run_pusht.py phase0
python scripts/run_pusht.py f0 --codecs dinov2s,siglip2l --seed 20261203
python scripts/run_pusht.py decoders --codecs dinov2s,siglip2l --seed 20261203
python scripts/run_pusht.py rollout --arms latent,pixel_d0,pixel_d1,pixel_d2 --seed 20261203
python scripts/run_pusht.py handoff --protocols p1_d0,p1_d1,p1_d2,p2_d2,p3_d1 --seed 20261203
python scripts/run_pusht.py qualitative --seed 20261203
python scripts/summarize_pusht.py
```

Outputs live in `artifacts_pusht/` and `runs_pusht/`; see
[`docs/pusht.md`](docs/pusht.md).

## Outputs

All generated outputs are git-ignored:

* `runs/<run_id>/`: resolved config, manifest, self-check report, asset lock,
  plan, per-job records and logs.
* `artifacts/`: CLEVRER main-study checkpoints and metrics.
* `artifacts_ttproj/`, `runs_ttproj/`: TT-projection outputs.
* `artifacts_pusht/`, `runs_pusht/`: Push-T outputs.

Each formal evaluation fixes the evaluation plan and records its SHA-256
digest. Run manifests record git state, environment, and asset checks.

## Tests

```bash
pytest -q
```

The unit tests exercise config/catalog parsing, job expansion, planning and
artifact validation, plus the downstream job-count checks. They do not need
a GPU or external assets.

## License

This code is released under the [MIT License](LICENSE).
Third-party dependencies, datasets, model checkpoints, and the optional
AlexNet LPIPS weights remain under their own licenses and are not included in
this repository.

## Provenance

This repository was automatically generated by DeepSeek V4.1 Flash 1214 under
the OpenCode 2.6.4 framework. Although it has undergone human review, it is
still not guaranteed to fully reflect the actual experimental repository.
