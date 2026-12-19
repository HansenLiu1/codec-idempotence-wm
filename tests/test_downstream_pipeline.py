from __future__ import annotations

from collections import Counter
from pathlib import Path

from ldclean.catalog import load_catalog
from ldclean.config import load_config
from ldclean.planner import expand_jobs

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_catalog(ROOT / "configs" / "catalog.yaml")
CODECS = ["dinov2s", "dinov3l", "siglip2l"]
SEEDS = ["20261203", "20261204", "20261205"]


def _jobs(config_name: str):
    config = load_config(ROOT / "configs" / config_name, base_dir=ROOT)
    return config, expand_jobs(config, CATALOG)


def test_audit_stage2_pipeline_count():
    config, jobs = _jobs("run.formal-audit-stage2.yaml")
    assert config.run_id == "formal-a-audit-stage2"
    assert len(jobs) == 36
    counts = Counter(job.experiment for job in jobs)
    assert counts == {
        "audit_codecs": 3,
        "eval_single_step": 9,
        "rollout_latent": 9,
        "rollout_pixel": 9,
        "probe_roundtrip": 3,
        "probe_optimize": 3,
    }
    for job in jobs:
        assert job.runner is not None
        if job.experiment in ("audit_codecs", "probe_roundtrip", "probe_optimize"):
            assert set(job.selector) == {"codec"}
        else:
            assert job.selector["seed"] in SEEDS
            assert job.selector["codec"] in CODECS


def test_core_handoff_pipeline_count():
    config, jobs = _jobs("run.formal-handoff-core.yaml")
    assert config.run_id == "formal-a-handoff-core"
    assert len(jobs) == 144
    counts = Counter(job.experiment for job in jobs)
    handoffs = [
        "handoff_p1_old",
        "handoff_p1_a0",
        "handoff_p1_a1",
        "handoff_p2_a1",
        "handoff_p3_a0",
    ]
    assert counts == {**{name: 27 for name in handoffs}, "robustness": 9}

    for job in jobs:
        assert job.runner is not None
        if job.experiment in handoffs:
            assert job.selector["giver"] in CODECS
            assert job.selector["receiver"] in CODECS
            assert job.selector["seed"] in SEEDS
        else:
            assert job.selector["codec"] in CODECS
            assert job.selector["seed"] in SEEDS

    for name in handoffs:
        subset = [job for job in jobs if job.experiment == name]
        self_pairs = [job for job in subset
                      if job.selector["giver"] == job.selector["receiver"]]
        assert len(self_pairs) == 3 * 3
        paths = {job.produces[0].path for job in subset}
        assert len(paths) == len(subset)


def test_d3d4_handoff_pilot_is_seed_restricted():
    config, jobs = _jobs("run.formal-handoff-d3d4.yaml")
    assert config.run_id == "formal-a-handoff-d3d4"
    assert config.seeds() == (20261203,)
    assert len(jobs) == 36
    counts = Counter(job.experiment for job in jobs)
    expected = {
        "handoff_p1_d3": ("decoder.perc.final",),
        "handoff_p1_d4": ("decoder.perc_idem.final",),
        "handoff_p2_d4": ("decoder.perc_idem.final",),
        "handoff_p3_d3": ("decoder.perc.final",),
    }
    assert counts == {name: 9 for name in expected}
    for job in jobs:
        assert job.selector["seed"] == "20261203"
        assert job.selector["giver"] in CODECS
        assert job.selector["receiver"] in CODECS
        refs = {state.requirement.ref for state in job.requirements
                if state.requirement.kind == "artifact"}
        for decoder_ref in expected[job.experiment]:
            assert decoder_ref in refs

    assert sum(len(expand_jobs(load_config(
        ROOT / "configs" / name, base_dir=ROOT), CATALOG))
        for name in ("run.formal-audit-stage2.yaml",
                     "run.formal-handoff-core.yaml",
                     "run.formal-handoff-d3d4.yaml")) == 216
