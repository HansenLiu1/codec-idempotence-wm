# Formal downstream evaluation pipeline

The downstream evaluation stage assumes the following checkpoints already
exist under `artifacts/`:

- F0 (`f_nmse`): 3 codecs × 3 seeds (`20261203`–`20261205`);
- D1 (`decoder_recon`) and D2 (`decoder_idem`): 3 codecs × 3 seeds;
- D3 (`decoder_perc`) and D4 (`decoder_perc_idem`): 3 codecs × seed
  `20261203`.

It trains nothing, does not use F1–F6 checkpoints, and does not overwrite
existing artifacts.

## Configs

| Config | Run ID | Experiments | Jobs |
|---|---|---|---:|
| `configs/run.formal-audit-stage2.yaml` | `formal-a-audit-stage2` | `audit_codecs`, `eval_single_step`, `rollout_latent`, `rollout_pixel`, `probe_roundtrip`, `probe_optimize` | 3 + 9 + 9 + 9 + 3 + 3 = **36** |
| `configs/run.formal-handoff-core.yaml` | `formal-a-handoff-core` | `handoff_p1_old`, `handoff_p1_a0`, `handoff_p1_a1`, `handoff_p2_a1`, `handoff_p3_a0`, `robustness` | 5 × 27 + 9 = **144** |
| `configs/run.formal-handoff-d3d4.yaml` | `formal-a-handoff-d3d4` | `handoff_p1_d3`, `handoff_p1_d4`, `handoff_p2_d4`, `handoff_p3_d3` | 4 × 9 = **36** |

Total: **216 jobs**.

The D3/D4 handoff config is restricted to seed `20261203` because D3/D4 are
single-seed exploratory arms. Do not present those results as 3-seed
significance results.

All handoff protocols use the full 3×3 giver–receiver grid, including self
pairs. Outputs are written under separate paths:

```text
artifacts/handoff/p1_old/...        P1[D0]
artifacts/handoff/p1_a0/...         P1[D1]
artifacts/handoff/p1_a1/...         P1[D2]
artifacts/handoff/p2_a1/...         P2[D2]
artifacts/handoff/p3_a0/...         P3[D1]
artifacts/handoff/p1_d3/...         P1[D3], seed 20261203 only
artifacts/handoff/p1_d4/...         P1[D4], seed 20261203 only
artifacts/handoff/p2_d4/...         P2[D4], seed 20261203 only
artifacts/handoff/p3_d3/...         P3[D3], seed 20261203 only
```

Stage-2 outputs go to:

```text
artifacts/audit/{codec}/metrics.json
artifacts/eval_single_step/{codec}/seed-{seed}/metrics.json
artifacts/rollout_latent/{codec}/seed-{seed}/metrics.json
artifacts/rollout_pixel/{codec}/seed-{seed}/metrics.json
artifacts/probe/roundtrip/{codec}/metrics.json
artifacts/probe/optimize/{codec}/metrics.json
artifacts/robustness/{codec}/seed-{seed}/metrics.json
```

## Running

From the repository root, after placing the required assets (see
[`assets.md`](assets.md)):

```bash
# Plan / self-check only (no writes, no execution)
python main.py --config configs/run.formal-audit-stage2.yaml --no-write

# Run one config
python main.py --config configs/run.formal-audit-stage2.yaml --execute

# Subsequent stages
python main.py --config configs/run.formal-handoff-core.yaml --execute
python main.py --config configs/run.formal-handoff-d3d4.yaml --execute
```

Formal stage-2 and handoff configs use a conservative inference batch for the
1024-channel codecs. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is
recommended on memory-constrained GPUs. All three formal configs use
`overwrite: false`.

## Ordering and checks

1. `run.formal-audit-stage2.yaml` audits codec reconstruction floors and runs
   F0 diagnostics and rollouts.
2. `run.formal-handoff-core.yaml` runs the five core handoff protocols and
   the D2 robustness audit.
3. `run.formal-handoff-d3d4.yaml` runs the single-seed D3/D4 handoff pilot.

Before a full launch, run a small smoke config (small `clips`, one codec, one
seed) to verify runner execution and output paths. Do not mix outputs from
different filter versions or training-arm definitions.
