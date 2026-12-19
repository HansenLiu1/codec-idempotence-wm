# AlexNet LPIPS weights

The D3/D4 perceptual decoder arms (`decoder_perc`, `decoder_perc_idem` and the
D3/D4 handoff variants) use a frozen LPIPS v0.1 AlexNet trunk with five
calibrated linear heads. The weight file is **not redistributed** with this
repository.

To enable D3/D4, place the pinned checkpoint at:

```text
ldclean/training/weights/alexnet.pt
```

or point `ALEXNET_LPIPS_WEIGHTS` (environment variable) or the
`external.alexnet_weights` entry in a run YAML at the file.

The reference checkpoint used in the paper has size 9,889,827 bytes and
SHA-256:

```text
8c293414102092f0f96b0fa32e0b291f9fac9b5382af61a623275b83424e612d
```

It is a `torch.save` payload containing either the raw `LPIPSAlexNet`
state dict or a dictionary with `format: "v10-lpips-alexnet-1"` and
`state_dict`. The architecture and calibration heads are defined in
`ldclean/training/perceptual.py`; follow the official LPIPS v0.1 AlexNet
weights for the source parameters.

The core D0/D1/D2 arms, the F0 predictor and all non-perceptual evaluation
runners do **not** need this file.
