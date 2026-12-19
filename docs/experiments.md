# Experiment inventory and protocol

The repository implements the complete clean-room experiment suite for the
paper: codec auditing, predictor training (F0–F6), single-step evaluation,
latent/pixel rollouts, gradient and geometry probes, decoder calibration
(D1–D4), cross-encoder handoff protocols (P1–P3), robustness auditing, plus
two separate pipelines for inference-time projections (TT-Pixel/TT-Latent)
and Push-T external validation.

## In scope

| Stage | Experiments | Purpose | Main role |
|---|---|---|---|
| 0 | `audit_codecs` | reconstruction floors, brightness bias, decoder key checks | validity and cross-codec normalization |
| 1 | `f_nmse` (F0; 3 codecs × 3 seeds) | frozen-codec NMSE predictors | base model for closed-loop experiments |
| 1 | `f_pixel` / `f_pixel_ft` (F1/F2), `f_roundtrip` / `f_roundtrip_ft` (F3/F4), `f_nmse_ft` (F5), `f_mixed_ft` (F6) | predictor-side alternatives and controls | can predictor-side tuning replace decoder idempotence? |
| 2 | `eval_single_step` | teacher-forced one-step metrics | predictor quality and frame-3 baseline |
| 2 | `rollout_latent` | direct latent write-back, 5 steps | interface-free rollout reference |
| 2 | `rollout_pixel` | pixel-feedback self rollout with original D0 | closed-loop drift diagnosis |
| 2 | `probe_roundtrip` | gradient geometry through E–G–E | observation-gradient misalignment |
| 2 | `probe_optimize` | direct latent optimization under pixel/round-trip loss | pixel fidelity vs latent manifold |
| 3 | `decoder_recon` (D1; legacy `a0`) | reconstruction-only decoder fine-tune | high-PSNR control |
| 3 | `decoder_idem` (D2; legacy `a1`) | reconstruction + \(E(G(z)) \approx z\) | primary idempotence intervention |
| 3 | `decoder_perc` (D3) | \(L_1\) + AlexNet LPIPS | encoder-decoupled perceptual control |
| 3 | `decoder_perc_idem` (D4) | \(L_1\) + AlexNet LPIPS + idempotence | combined perceptual and interface calibration |
| 4 | `handoff_p1_old` | giver-only D0 | P1[D0] baseline |
| 4 | `handoff_p1_a0` | giver-only D1 | P1[D1] fidelity control |
| 4 | `handoff_p1_a1` | giver-only D2 | P1[D2]: unseen receiver encoder |
| 4 | `handoff_p1_d3`, `handoff_p1_d4` | giver-only D3/D4 | exploratory P1 controls |
| 4 | `handoff_p2_a1` | full grid, both sides use D2 | P2[D2]: deployable system |
| 4 | `handoff_p2_d4` | full grid, both sides use D4 | exploratory P2 control |
| 4 | `handoff_p3_a0` | full grid, both sides use D1 | P3[D1]: reconstruction control |
| 4 | `handoff_p3_d3` | full grid, both sides use D3 | exploratory P3 control |
| 4 | `robustness` | JPEG/noise/blur/quantization, motion bins, copy baseline, edge energy | anti-shortcut audit |

The fixed EVAL and training configs are in `configs/run.formal-*.yaml`;
`configs/run.smoke-*.yaml` provide tiny pipeline checks. See
[`downstream-a-pipeline.md`](downstream-a-pipeline.md) for the formal
evaluation/handoff launch order and job counts.

## Event filtering (filter v2)

Clips are filtered with CLEVRER annotations before any experiment runs.
Events are mapped to the next sampled frame with
`ceil((frame - start) / stride)`.

- A clip is kept unless a collision occurs in the first three sampled frames,
  or an enter occurs at sampled positions 1–2.
- Enter/exit at the first sampled frame is initialization and is ignored;
  exits in the first three sampled frames are ignored.
- Later collision and exit events are allowed.
- A later enter event masks the current and next two supervised positions, so
  an enter at sampled frame 5 masks positions 5–7.
- Clips whose five supervised positions are all masked are dropped.

On the formal 8-frame / stride-4 plan (40,000 train clips, 20,000 validation
clips) filter v2 leaves **29,051** train clips and **14,445** validation clips,
yielding 18 groups/epoch, 900 steps/epoch and 2,700 steps over 3 epochs for
F0. The filter uses only annotations and fixed data/evaluation seeds; training
seeds do not change the clean clip set or epoch order. Evaluation uses the
fixed first 256 clean, usable validation clips.

Artifacts produced with the earlier filter version (v1, 28,634 clips /
2,550 steps) are **not comparable** to filter-v2 runs and must not be mixed
with current tables.

## Cross-encoder protocols

The protocols are kept separate on purpose:

- **P1 (zero-shot generalization)**: only the giver's decoder changes. The
  receiver keeps its untouched original decoder D0 and was never trained on
  the giver's pixels. This is the only protocol supporting a claim about
  unseen heterogeneous encoders.
- **P2 (system)**: every participant uses its own D2 decoder (or D4 in the
  exploratory variant). This tests the deployable system, not unseen-receiver
  generalization.
- **P3 (fidelity control)**: same as P2 with D1 decoders (or D3 in the
  exploratory variant). It separates idempotence from better reconstruction
  or perceptual quality.

Every protocol runs the full 3×3 giver–receiver grid, including self pairs
(`giver == receiver`). Self pairs are the baseline for `cross/self` and
`MSE/copy`; they are not evidence for cross-encoder generalization. New
D3/D4 protocols follow the same rule.

Report `MSE/copy` and `cross/self` alongside absolute metrics. Absolute latent
MSE is not comparable across codecs with different channel counts and copy
baselines. At least three training seeds for core arms (D1, D2, F0) and at
least two for exploratory arms are needed before calling a difference
significant; single-seed D3/D4 arms are exploratory only.

The handoff runner uses one predicted prefix frame by default: the giver
predicts frame 3, the receiver continues at frames 4–7 with pixel feedback,
and the paired control is the receiver's own five-step pixel rollout. All
latent metrics are computed in the receiver's latent space; `cross/self` is
reported per step and as a paired bootstrap over validation videos. Under
bilateral P2/P3 deployment, `cross/self` can invert because improving the
receiver's own decoder lowers the self denominator; use `MSE/copy` for those
comparisons.

## Evaluation metrics

Runners record latent MSE/NMSE against true latents, copy-frame/copy-latent
baselines, decoded pixel L1/MSE/PSNR against ground truth, codec-floor
reconstruction, step geometry (cosine and norm ratio of predicted
displacements), pixel-feedback error \(E(D(\hat z)) - \hat z\) and its
ratio/cosine to the true step, and object-level NCC kinematics where
applicable. Bootstrap intervals resample whole videos. Exact metric fields
are written to each artifact's `metrics.json`; see [`schema.md`](schema.md)
for the artifact layout and run records.

## Out of scope

- the 500-step diagnostic runs and lambda sweep;
- history-roundtrip augmentation and on-policy DAgger (optional controls);
- the single-ball renderer and earlier paper-version experiments;
- PANGAEA and unrelated datasets.

## Reproducibility notes

- Seeds for the formal study are `20261203`, `20261204`, `20261205`; the
  first seed is used for single-seed exploratory arms.
- The evaluation plan digest is locked and checked by runners that consume
  it. Artifact schemas and run metadata are pinned in run directories.
- Old artifacts from different filter versions, arm definitions or step
  budgets are not interchangeable; keep separate output roots when running
  variants.
