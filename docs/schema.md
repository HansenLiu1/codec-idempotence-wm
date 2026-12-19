# Configuration and artifact formats

All files are UTF-8.  YAML is used for human-authored configuration; JSON is
used for machine-written records.  Every JSON record has `schema_version: 1`.

## 1. Run file (`configs/run.yaml`)

```yaml
schema_version: 1
run:
  id: null              # null -> auto; otherwise a stable directory name
  overwrite: false
seed:
  base: 20261203
  count: 3
  # or: seeds: [20261203, 20261204]
selection: [f_nmse]
selectors:
  f_nmse:
    codec: [dinov2s, dinov3l, siglip2l]
paths:
  runs: runs
  artifacts: artifacts
  cache: cache
  reports: reports
  logs: logs
external:
  clevrer_root: "${CLEVRER_ROOT:-data/CLEVRER}"
  assets: "${LATENTDYNAMICS_ASSETS:-data/assets}"
  raev2_src: "{assets}/RAEv2/src"
  raev2_decoder_config: "{assets}/RAEv2/configs/decoder/ViTXL"
  dinov2_hub: "{assets}/DINOv2/hub"
  dinov2_weights: "{assets}/DINOv2/dinov2_vits14_reg4_pretrain.pth"
  dinov3_root: "{assets}/RAE/raev2_dinov3l_k7_general_codec"
  dinov3_weights: "{dinov3_root}/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
  siglip2_hf_cache: "{assets}/SigLIP2/hf_cache"
  alexnet_weights: "${ALEXNET_LPIPS_WEIGHTS:-ldclean/training/weights/alexnet.pt}"
  natural_videos: "${NATURAL_VIDEOS:-data/natural_frames.npz}"
options:
  strict_checks: false
  require_gpu: false
  min_free_gb: 10
  hash_assets: false
  stop_on_error: true
  overwrite: false
  max_jobs: 0
  allow_dirty_git: true
experiment_params:
  f_nmse:
    data: {stride: 4, dev_clips: 256, limit_clips: 0}
    train: {epochs: 3, batch: 32, stage_steps: 50, lr: 0.0006}
```

Rules:

- `seed` is either `{base, count}` (seeds are `base .. base+count-1`) or
  `{seeds: [...]}`.  Duplicate seeds are rejected.
- `selection` entries are experiment IDs, shell globs (`f_*`), `stage:N`,
  `tag:X`, or `all` / `*`.
- `selectors` restricts dimension values for one experiment.  Values must be a
  subset of the catalog dimension; `seed` is restricted to the runtime seeds.
- `paths` are relative to `--base-dir` (default: the repository root).
- `external` values are strings; `${VAR}` and `${VAR:-default}` are expanded
  from the environment, and `{other_key}` references are resolved inside the
  map.  Relative paths are resolved against `--base-dir`.
- `options.min_free_gb` only warns; `options.require_gpu: true` makes a missing
  or undersized GPU a hard self-check error.
- `experiment_params` is free-form per experiment and is passed to the runner
  as `RunnerContext.params`.  The catalog owns prerequisites and outputs; the
  run file owns the recipe.

## 2. Catalog (`configs/catalog.yaml`)

```yaml
schema_version: 1
assets: { ... }
artifacts: { ... }
experiments: { ... }
```

### 2.1 Assets

An asset is anything external to a run: datasets, codec weights, source
trees, Python packages, environment variables, git checkouts.

```yaml
clevrer.train.annotations:
  kind: json_glob
  path: "{ext.clevrer_root}/annotations/train/*/annotation_*.json"
  min_items: 10000
  sample: 3
  expect: dict
  required_keys: [scene_index, object_property, motion_trajectory]
  required: true
```

Supported `kind` values:

| kind | validation |
|---|---|
| `dir` | exists; required `children`; file count; optional `min_items` |
| `file` | exists; `min_bytes` |
| `file_glob` | glob count `min_items`; total size `min_bytes_total` |
| `json_glob` | glob count; parses up to `sample` files; `expect` / `required_keys` |
| `json` | parses; `expect` / `required_keys` |
| `torch_checkpoint` | exists; size; valid zip or legacy pickle header |
| `python_package` | module importable; optional `min_version` |
| `env` | environment variable non-empty |
| `git_repo` | looks like a git worktree; reports commit/dirty state |

Common fields: `required`, `description`, `hash`, `sha256`, `min_bytes`,
`min_items`, `min_bytes_total`, `children`, `sample`, `expect`,
`required_keys`, `module`, `distribution`, `min_version`, `allow_empty`,
`recursive`.

`hash: true` (or `--hash`) computes sha256 for single-file assets and adds it
to `assets.lock.json`.  If `sha256` is declared, the computed value must match.

### 2.2 Artifacts

```yaml
f_nmse.final:
  path: "{artifacts}/f_nmse/{codec}/seed-{seed}/final.pt"
  kind: torch_checkpoint
  dimensions: [codec, seed]
  min_bytes: 1000000
```

- `path` is relative to `paths.artifacts` unless absolute.
- Allowed template fields: declared `dimensions`, plus `runs`, `run_dir`,
  `reports`, `cache`, `logs`, `artifacts`, `base_dir`.
- `kind` is one of `file`, `json`, `torch_checkpoint`, `dir`.
- Each artifact must have exactly one producing experiment.
- JSON artifacts may declare `expect: dict|list` and `required_keys`.

### 2.3 Experiments

```yaml
f_nmse:
  stage: 1
  description: Train the NMSE latent predictor F for one codec and seed.
  dimensions:
    codec: [dinov2s, dinov3l, siglip2l]
    seed: "$seeds"
  requires:
    - asset: clevrer.train.annotations
    - artifact: other.final
      selector: {codec: "$codec", seed: "$seed"}
    - package: pkg.torch
      min_version: "2.6.0"
    - gpu_memory_gb: 12
  requires_by:
    codec:
      dinov3l:
        - asset: dinov3.root
  produces: [f_nmse.final, f_nmse.metrics]
  runner: ldclean.experiments.f_nmse:run
```

- `dimensions`: literal value lists, or `seed: "$seeds"` for runtime seeds.
  The Cartesian product becomes jobs.
- `requires`: checked before the job is runnable.  Supported requirement
  kinds:
  - `asset`: asset ID; may use `{dimension}` templates;
  - `artifact`: artifact ID; use `match: same` or a `selector` with literal
    values / `$dimension` references;
  - `package`: package asset ID; optional `min_version`;
  - `env`: environment variable name;
  - `gpu_memory_gb`: minimum free GPU memory.
- `requires_by`: extra requirements selected by a dimension value.  This is
  how codec-specific encoder assets are attached.
- `produces`: artifact IDs.  The artifact's `dimensions` must be a subset of
  the experiment's dimensions.
- `runner`: `module:function` or `null`.  `null` means the experiment is
  configured but not implemented; the planner marks it `configured` and
  `--execute` reports `unimplemented`.
- `stage`, `enabled`, `tags`, `notes` are metadata for selection and display.

## 3. Run directory

```text
runs/<run_id>/
  config.source.yaml
  config.resolved.json
  manifest.json
  checks.json
  assets.lock.json
  plan.json
  execution.json
  experiments/<experiment>/<job>.json
  logs/<job>.log
```

### 3.1 `manifest.json`

```json
{
  "schema_version": 1,
  "run_id": "cr-20261203-165518-8360",
  "created_at": "2026-12-03T16:55:18+08:00",
  "config": {"path": "...", "sha256": "..."},
  "seeds": [20261203, 20261204, 20261205],
  "selection": ["f_nmse"],
  "checks": {"summary": {"ok": 48, "warn": 1, "error": 0, "skip": 5},
             "ok": true},
  "plan": {"selection": ["f_nmse"], "summary": {...}, "jobs": [...]},
  "git": {"commit": "...", "branch": "main", "dirty": true},
  "environment": {"python": "3.13.3", "packages": {...}},
  "paths": {...},
  "external": {...}
}
```

### 3.2 `checks.json`

```json
{
  "schema_version": 1,
  "started_at": "...",
  "finished_at": "...",
  "summary": {"ok": 0, "warn": 0, "error": 0, "skip": 0},
  "ok": true,
  "gpu": {"devices": [{"index": 0, "name": "...",
                        "total_gb": 8.0, "free_gb": 5.9}],
          "required_gb": 12.0},
  "items": [
    {"id": "codec.dinov2s.decoder", "kind": "asset", "status": "ok",
     "message": "1.5 GiB", "path": "...", "details": {"size_bytes": 1,
     "mtime": "..."}}
  ]
}
```

Status values: `ok`, `warn`, `error`, `skip`.  `ok` means no errors, and no
warnings when `--strict`.

### 3.3 `assets.lock.json`

```json
{
  "schema_version": 1,
  "generated_at": "...",
  "assets": {
    "codec.dinov2s.decoder": {
      "status": "ok",
      "kind": "torch_checkpoint",
      "path": "...",
      "size_bytes": 1,
      "mtime": "...",
      "sha256": "..."
    }
  }
}
```

The lock is intended to be committed or archived with a paper result.  It
records what was actually on disk, not what the catalog expected.

### 3.4 `plan.json`

```json
{
  "schema_version": 1,
  "selection": ["f_nmse"],
  "summary": {"done": 0, "ready": 0, "configured": 9, "blocked": 0},
  "required_asset_ids": ["..."],
  "required_gpu_gb": 12.0,
  "jobs": [
    {
      "experiment": "f_nmse",
      "key": "f_nmse[codec=dinov2s,seed=20261203]",
      "selector": {"codec": "dinov2s", "seed": "20261203"},
      "stage": 1,
      "status": "configured",
      "runner": null,
      "dependencies": [],
      "missing": [],
      "requirements": [
        {"kind": "asset", "ref": "data.clevrer.train.annotations",
         "status": "ok", "message": "10000 files, 1.2 GiB"}
      ],
      "produces": [
        {"artifact": "f_nmse.final[codec=dinov2s,seed=20261203]",
         "path": "..."}
      ],
      "order": 1
    }
  ]
}
```

Job keys are stable and use sorted dimension names.  Execution order is
topological: producers before consumers, then `(stage, experiment, key)`.

### 3.5 Experiment record

```json
{
  "schema_version": 1,
  "experiment": "f_nmse",
  "job": "f_nmse[codec=dinov2s,seed=20261203]",
  "seed": "20261203",
  "selector": {"codec": "dinov2s", "seed": "20261203"},
  "status": "completed",
  "runner": "ldclean.experiments.f_nmse:run",
  "started_at": "...",
  "finished_at": "...",
  "duration_s": 123.4,
  "command": null,
  "outputs": ["..."],
  "metrics": {},
  "error": null,
  "traceback": null
}
```

Status values written by the framework: `completed`, `failed`, `blocked`,
`skipped`, `unimplemented`.

## 4. Runner contract

```python
from ldclean.runner import RunnerContext

def run(ctx: RunnerContext) -> dict | None:
    # read ctx.job.selector, ctx.seed, ctx.config, ctx.checks, ctx.run_dir
    # write the declared artifacts yourself
    return {"metric": 0.0}
```

The framework validates all `produces` artifacts after the call.  If any is
missing or invalid, the record is `failed` even if the function returned
normally.  Runners are self-contained modules inside `ldclean`.

## 5. Evaluation protocol notes

The catalog names the artifacts and the runners implement the metric
formulas.  The shared evaluation contract is:

- frame contract: 8 frames, `f0..f2` history, `f3..f7` supervised, stride 4;
- free rollouts start from exactly the three real history frames and score
  `t=3..7`;
- `step_cos_realprev`: predicted latent displacement vs true displacement
  from the true previous frame;
- `step_cos_generated`: predicted displacement vs true displacement from the
  latent that actually entered the history;
- pixel feedback: `E(G(pred)) - pred`, its ratio to the real step and its
  cosine with the real step;
- interface direction cosine: NCC object displacement in `G(pred)`;
- copy and codec-floor baselines;
- 256 validation clips, entry positions masked, bootstrap by video;
- handoff: giver prefix, receiver pixel-feedback continuation, `cross/self`
  and `MSE/copy` within one receiver.

These definitions are shared by the runners and documented in the artifact
metrics records.

