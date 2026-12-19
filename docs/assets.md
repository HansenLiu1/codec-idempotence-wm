# External data and model assets

This repository contains **code and documentation only**. Datasets,
third-party source trees, pretrained codecs and perceptual weights are **not**
redistributed. Obtain them from their official releases and follow their
respective licenses and terms of use.

## 1. Recommended layout and environment variables

By default the code looks under `data/` below the repository root. Every
location can be overridden with an environment variable or with the
`external:` block of a run YAML (see `configs/run.yaml`).

```text
codec-idempotence-wm/
  data/                                  # git-ignored
    CLEVRER/                             # $CLEVRER_ROOT
      annotations/{train,validation}/<group>/annotation_*.json
      videos/{train,validation}/<group>/video_*.mp4
    assets/                              # $LATENTDYNAMICS_ASSETS
      RAEv2/                             # $RAEV2_SRC = .../RAEv2/src
        src/                             # stage1/rae.py, encoders/, ...
        configs/decoder/ViTXL/           # $RAEV2_DECODER_CONFIG
          config.json
      RAE/
        raev2_dinov2s_k1_imagenet_codec/
          decoder.pt
          stats.pt
        raev2_dinov3l_k1_imagenet_codec/
          decoder.pt
          stats.pt
        raev2_siglip2l_k1_imagenet_codec/
          decoder.pt
          stats.pt
        raev2_dinov3l_k7_general_codec/  # $DINOV3_ROOT
          native/dino_source/            # local DINOv3 network source
          dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
      DINOv2/                            # $DINOV2_HUB = .../DINOv2/hub
        hub/hubconf.py
        dinov2_vits14_reg4_pretrain.pth  # $DINOV2_WEIGHTS
      SigLIP2/hf_cache/                  # $SIGLIP2_HF_CACHE
    natural_frames.npz                   # $NATURAL_VIDEOS (.npz or video file)
    pusht_noise/                         # $PUSHT_ROOT
      train/{seq_lengths.pkl,states.pth,velocities.pth,
             rel_actions.pth,abs_actions.pth}
      val/{seq_lengths.pkl,states.pth,rel_actions.pth}
```

| Environment variable | Used by | Meaning |
|---|---|---|
| `CLEVRER_ROOT` | CLEVRER main experiments, TT-proj | CLEVRER videos and annotations |
| `LATENTDYNAMICS_ASSETS` | all codec-based experiments | root of third-party codec assets |
| `RAEV2_SRC` | codec loader | pinned RAEv2 source tree (`stage1/rae.py`) |
| `RAEV2_DECODER_CONFIG` | codec loader | ViT-XL decoder config directory (`config.json`) |
| `DINOV2_HUB` | codec loader | local clone of the DINOv2 repository (`hubconf.py`) |
| `DINOV2_WEIGHTS` | codec loader | `dinov2_vits14_reg4_pretrain.pth` |
| `DINOV3_ROOT` | codec loader | directory with `native/dino_source` and DINOv3 weights |
| `DINOV3_WEIGHTS` | codec loader | `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` |
| `SIGLIP2_HF_CACHE` | codec loader | Hugging Face cache with the SigLIP2 ViT-L checkpoint |
| `NATURAL_VIDEOS` | `audit_codecs` | `.npz` with a `frames` array or a single video file |
| `ALEXNET_LPIPS_WEIGHTS` | D3/D4 arms only | pinned `alexnet.pt` (see below) |
| `PUSHT_ROOT` | Push-T pipeline | extracted `pusht_noise` dataset |
| `LATENTDYNAMICS_ROOT` | TT-proj, Push-T | working root for `artifacts*` and `runs*` (default: repo root) |

Example (bash):

```bash
export CLEVRER_ROOT=/mnt/data/CLEVRER
export LATENTDYNAMICS_ASSETS=/mnt/data/codec-assets
export PUSHT_ROOT=/mnt/data/pusht_noise
export NATURAL_VIDEOS=/mnt/data/ssv2_64.npz
```

## 2. Asset details and sources

### RAEv2 source and frozen codecs

* **RAEv2 source** (`RAEV2_SRC`): the pinned RAEv2 implementation (Singh et
  al., *Improved Baselines with Representation Autoencoders*). The loader
  imports `stage1.rae.RAE` and patches local loading for the three encoders.
* **Decoder config** (`RAEV2_DECODER_CONFIG`): the ViT-XL decoder config from
  RAEv2 (`configs/decoder/ViTXL/config.json`).
* **Codec checkpoints** (`LATENTDYNAMICS_ASSETS/RAE/...`): three RAEv2 k1
  codecs, each containing `decoder.pt` and `stats.pt`:
  * `raev2_dinov2s_k1_imagenet_codec` (384 channels),
  * `raev2_dinov3l_k1_imagenet_codec` (1024 channels),
  * `raev2_siglip2l_k1_imagenet_codec` (1024 channels).

  Keep the official filenames; the code validates decoder state-dict keys
  strictly.

### Encoder backbones

* **DINOv2** (`DINOV2_HUB`, `DINOV2_WEIGHTS`): local checkout of
  `facebookresearch/dinov2` containing `hubconf.py`, plus
  `dinov2_vits14_reg4_pretrain.pth`. The code loads `dinov2_vit-s` with
  register tokens from this local directory.
* **DINOv3** (`DINOV3_ROOT`, `DINOV3_WEIGHTS`): the `raev2_dinov3l_k7_general_codec`
  package used by RAEv2, containing `native/dino_source` and
  `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`. Follow the official
  DINOv3 / RAEv2 release for access.
* **SigLIP2** (`SIGLIP2_HF_CACHE`): Hugging Face cache directory holding the
  SigLIP2 ViT-L checkpoint expected by the RAEv2 `siglip2-vit-l` encoder. The
  loader sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so make sure the
  cache is complete before running experiments.

### CLEVRER

* Dataset: **CLEVRER** (Yi et al., ICLR 2020), official `train` and
  `validation` splits. Point `CLEVRER_ROOT` at the directory containing
  `annotations/` and `videos/`.
* `configs/catalog.yaml` expects the standard group subdirectories:
  `annotations/{split}/*/annotation_*.json` and
  `videos/{split}/*/video_*.mp4`.
* The clean evaluation protocol uses 256 validation clips and a locked plan
  digest; no derived CLEVRER annotations are shipped here. The code rebuilds
  clip plans deterministically from the raw annotations.

### Natural frames for the codec audit

* `audit_codecs` measures reconstruction floors on natural frames in addition
  to CLEVRER. A subset of **Something-Something V2** (Goyal et al., ICCV 2017)
  frames is expected in a single `.npz` file with a `frames` array
  (`N x H x W x 3`, uint8) or a single video file (for example the 64-frame
  natural-frame sample used in the paper). The catalog asset check expects a
  file, so point `NATURAL_VIDEOS` at the `.npz` or video file rather than a
  directory.
* This asset is only required by `audit_codecs`; set `NATURAL_VIDEOS` or
  update `external.natural_videos` in the run YAML.

### Push-T

* Dataset: the `pusht_noise` release used by DINO-WM (Zhou et al., ICML 2025).
  Point `PUSHT_ROOT` at the extracted directory containing `train/` and
  `val/`.
* Expected files:
  * `train/seq_lengths.pkl`, `train/states.pth`, `train/velocities.pth`,
    `train/rel_actions.pth`, `train/abs_actions.pth`;
  * `val/seq_lengths.pkl`, `val/states.pth`, `val/rel_actions.pth`.
* The pipeline performs its own deterministic split of 256 held-out episodes
  from the training pool and only reads the official `val` split as an extra
  sanity summary.

### AlexNet LPIPS weights (D3/D4 and perceptual diagnostics only)

* The D3/D4 perceptual arms use an encoder-independent **LPIPS v0.1 AlexNet**
  distance. The architecture and the five calibration heads are implemented
  in `ldclean/training/perceptual.py`.
* The `alexnet.pt` checkpoint is **not redistributed**. Place the pinned file
  at `ldclean/training/weights/alexnet.pt` (see the README in that directory)
  or set `ALEXNET_LPIPS_WEIGHTS`. The 9,889,827-byte reference file has
  SHA-256 `8c293414102092f0f96b0fa32e0b291f9fac9b5382af61a623275b83424e612d`.
* It is convertible from the official LPIPS v0.1 AlexNet trunk and linear
  calibration weights and stored as a `torch.save` state dict (optionally
  wrapped as `{"format": "v10-lpips-alexnet-1", "state_dict": ...}`).
* The core **F0, D0, D1, D2** experiments and all non-perceptual evaluation
  runners do not need this file.

## 3. Checking missing assets

`python main.py --config configs/run.yaml --no-write` expands the selected
jobs, checks every required asset and prints a `blocked`/`ready` plan with
the missing paths. Add `--hash` to compute SHA-256 for single-file assets.
`python main.py --list` and `python main.py --describe <experiment>` do not
touch external assets.
