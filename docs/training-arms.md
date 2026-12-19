# Training arms and protocol

Three independent namespaces are used throughout the code and configs:

- `F*`: latent predictor arms (the dynamics model F).
- `D*`: visual decoder arms (the decoder D).
- `P1/P2/P3`: cross-encoder handoff protocols.

`D0` is the original pretrained RAEv2 decoder and is **not** a training arm;
the decoder training arms are D1–D4.

## 1. Naming

| New | Legacy / catalog ID | Meaning |
|---|---|---|
| F0 | `f_nmse` | per-channel sigma-normalized MSE predictor from scratch |
| F1 | `f_pixel` | pixel-space \(L_1\) + perceptual predictor from scratch |
| F2 | `f_pixel_ft` | F1 objective fine-tuned from F0 |
| F3 | `f_roundtrip` | round-trip perceptual predictor from scratch |
| F4 | `f_roundtrip_ft` | F3 objective fine-tuned from F0 |
| F5 | `f_nmse_ft` | NMSE fine-tune control from F0 |
| F6 | `f_mixed_ft` | NMSE + pixel + perceptual fine-tune from F0 |
| D0 | — | pretrained decoder (no training) |
| D1 | `decoder_recon`, legacy `a0` | \(L_1\)-only decoder |
| D2 | `decoder_idem`, legacy `a1` | \(L_1\) + idempotence decoder |
| D3 | `decoder_perc` | \(L_1\) + AlexNet LPIPS decoder |
| D4 | `decoder_perc_idem` | \(L_1\) + AlexNet LPIPS + idempotence decoder |
| P1[D0] | `handoff_p1_old` | giver uses D0, receiver keeps D0 |
| P1[D1] | `handoff_p1_a0` | giver uses D1, receiver keeps D0 |
| P1[D2] | `handoff_p1_a1` | giver uses D2, receiver keeps D0 |
| P1[D3] | `handoff_p1_d3` | giver uses D3, receiver keeps D0 |
| P1[D4] | `handoff_p1_d4` | giver uses D4, receiver keeps D0 |
| P2[D2] | `handoff_p2_a1` | both sides use D2 |
| P2[D4] | `handoff_p2_d4` | both sides use D4 |
| P3[D1] | `handoff_p3_a0` | both sides use D1 |
| P3[D3] | `handoff_p3_d3` | both sides use D3 |

## 2. Predictor arms F0–F6

All F arms share the same clean data plan, the same per-channel sigma plan and
the same model architecture. Only initialization and training loss change.

```text
z_hat = F(history)
z     = E(x)

N(z_hat, z) = per-channel sigma-normalized MSE
P(z_hat, z) = DecoderFeatureDistance(phi(z_hat), phi(z))
Q(z_hat, z) = DecoderFeatureDistance(phi(E(G0(z_hat))), phi(z))
```

`phi` captures frozen original-decoder `G0` features at layers
`6/12/18/24/27` with weights `0.1/0.3/0.3/0.2/0.1`
(`ldclean/eval/features.py`). `P` is a pixel/decode perceptual term; `Q` is a
round-trip perceptual term. The round-trip path uses the differentiable
`encode_grad` for `E`; decoded pixels are clamped to `[0, 1]` before the
\(L_1\) term.

| Arm | Init | Loss | Seeds | Codecs | Purpose |
|---|---|---|---|---|---|
| F0 | scratch | `N` | 3 | 3 | baseline |
| F1 | scratch | `L1(G0(z_hat), x) + beta*P` | 1 | 3 | pixel-only from scratch |
| F2 | F0 | `L1(G0(z_hat), x) + beta*P` | 1 | 3 | pixel fine-tune |
| F3 | scratch | `L1(G0(z_hat), x) + beta*Q` | 1 | 3 | round-trip from scratch (exploratory) |
| F4 | F0 | `L1(G0(z_hat), x) + beta*Q` | 1 | 3 | round-trip fine-tune |
| F5 | F0 | `N` | 1 | 3 | compute control for F2/F4/F6 |
| F6 | F0 | `N + L1(G0(z_hat), x) + beta*P` | 1 | 3 | mixed fine-tune |

Defaults:

- `beta = 0.1`; the NMSE and \(L_1\) terms keep weight 1.
- F0 runs 2700 steps (3 epochs on the clean filter-v2 pool).
- F1 and F3 train from scratch with the F0 budget (2700 steps, lr `6e-4`).
- F2, F4, F5 and F6 start from the F0 final checkpoint and run one extra clean
  epoch (900 steps, lr `1e-4`). F5 is the equal-budget control.
- F3 is exploratory; do not argue that round-trip perceptual training fails
  unless convergence is separately established.
- All F arms train against the original decoder `G0`, never D1–D4, so that
  predictor and decoder interventions are not confounded.
- The single seed used for the exploratory 1-seed arms is `20261203`, matching
  the first F0 seed for paired comparisons.

The evaluation and handoff runners consume the F0 checkpoint
(`artifacts/f_nmse/<codec>/seed-<seed>/final.pt`). F1–F6 are training and
representation-diagnostic arms.

## 3. Decoder arms D0–D4

All D arms start from D0, train only the decoder `G`, keep `E` frozen but
differentiable, and use the same data plan, optimizer and step budget.

```text
R(z)    = ||E(G(z)) - z||_2^2 / ||z||_2^2
A(u, x) = AlexNet LPIPS(u, x), frozen
```

| Arm | Init | Loss | Seeds | Purpose |
|---|---|---|---|---|
| D0 | pretrained | none (no training) | — | reference |
| D1 | D0 | `L1(G(z), x)` | 3 | reconstruction control |
| D2 | D0 | `L1(G(z), x) + alpha*R` | 3 | idempotence intervention |
| D3 | D0 | `L1(G(z), x) + beta*A` | 1 pilot | perceptual control |
| D4 | D0 | `L1(G(z), x) + beta*A + alpha*R` | 1 pilot | perceptual + idempotence |

Defaults:

- `alpha = 1`, `beta = 0.1`.
- D3/D4 use **AlexNet LPIPS**, not RAEv2 decoder-feature LPIPS. A decoder-
  feature perceptual distance on an image requires `E(image)` first and
  overlaps with the idempotence objective; AlexNet LPIPS acts directly on
  pixels and stays structurally orthogonal to `R`.
- AlexNet LPIPS inputs are RGB in `[0, 1]`; the wrapper maps them to
  `[-1, 1]` and applies the standard LPIPS scaling and five calibrated heads.
  The weight file is not distributed with this repository; see
  [`assets.md`](assets.md) and `ldclean/training/weights/README.md`. D0/D1/D2
  and F0 do not require it.
- F-side perceptual terms continue to use RAEv2 decoder features because F
  predicts a latent: `phi(z_hat)` vs `phi(z)` needs no extra encode.

### Decoder training recipe

| Item | Value |
|---|---|
| Train clips | 1000 clean clips |
| Val clips | 256 clean clips |
| Frames per clip | 8, stride 4, size 256 |
| Data seeds | `train_seed=20261127`, `val_seed=20261128` |
| Initialization | D0 original decoder |
| Trainable | `G` only; `E` frozen but differentiable |
| Optimizer | AdamW, lr `3e-5`, weight decay `0.01` |
| Schedule | 3 epochs x 250 steps = 750 steps, warmup 50, cosine, grad clip 1.0 |
| Effective batch | 32 frames |
| 1024-channel codecs | micro-batch 8 or 16 plus gradient accumulation to 32; keep 750 steps and the same frame order |

The job seed controls the shuffle order; all D arms with the same job seed see
the same frame order. Do not give D3/D4 more steps than D1/D2; exploratory
pilot settings are flagged as single-seed evaluations.

## 4. Handoff matrix

Every protocol runs the full `3 x 3` giver–receiver grid, **including the self
pairs** (`giver == receiver`). Self pairs are the baseline for `cross/self` and
`MSE/copy` and are not evidence for cross-encoder generalization. Under P1 a
self pair still changes the giver's decoder and measures a within-codec
decoder swap; under P2/P3 a self pair is an identity consistency check.

| Protocol | Giver D | Receiver D | Question |
|---|---|---|---|
| P1[D0] | D0 | D0 | original baseline |
| P1[D1] | D1 | D0 | reconstruction-only giver |
| P1[D2] | D2 | D0 | idempotent giver, zero-shot receiver |
| P1[D3] | D3 | D0 | perceptual giver, zero-shot receiver |
| P1[D4] | D4 | D0 | perceptual + idempotent giver |
| P2[D2] | D2 | D2 | deployable D2 system |
| P2[D4] | D4 | D4 | deployable D4 system |
| P3[D1] | D1 | D1 | reconstruction fidelity control |
| P3[D3] | D3 | D3 | perceptual fidelity control |

P1 is the only protocol supporting an unseen-receiver-encoder claim. P2 is
the deployable bilateral system; P3 separates the idempotence effect from the
reconstruction effect. Do not present P2 as cross-encoder generalization.

The core protocols (P1[D0–D2], P2[D2], P3[D1]) use three seeds
(`20261203`–`20261205`); the D3/D4 protocols are single-seed exploratory
pilots at seed `20261203`.

## 5. Anti-confusion rules

- D0 is not a training arm; D1–D4 are.
- D3/D4 use AlexNet LPIPS. F perceptual terms use RAEv2 decoder-feature
  distances. Do not write "LPIPS" without saying which one.
- P1[D2] is not P2[D2]. P1 keeps the receiver's original decoder D0; P2
  changes both sides.
- Self pairs are baselines, not cross-encoder evidence.
- F3/F4 are round-trip perceptual losses, not history-roundtrip adaptation or
  DAgger.
- F arms train against D0 only; D arms do not load F.
- Do not mix artifacts produced with different filters, arm definitions, or
  step budgets.
