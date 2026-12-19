from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from ldclean.catalog import load_catalog
from ldclean.checks import CheckItem, CheckReport, run_self_check
from ldclean.config import load_config
from ldclean.errors import CatalogError
from ldclean.planner import build_plan, expand_jobs


def _multi_object_annotation(visibilities, collision_frames=()):
    n_objects = len(visibilities)
    trajectory = [
        {
            "objects": [
                {"inside_camera_view": bool(visibilities[obj][t])}
                for obj in range(n_objects)
            ]
        }
        for t in range(128)
    ]
    return {
        "object_property": [{"object_id": obj} for obj in range(n_objects)],
        "motion_trajectory": trajectory,
        "collision": [
            {"object_ids": [0, 1], "frame_id": frame, "location": [0.0, 0.0, 0.0]}
            for frame in collision_frames
        ],
    }


def _event_annotation(visible, collision_frames=()):
    return _multi_object_annotation([visible], collision_frames)


CATALOG = """
schema_version: 1
assets:
  data.train:
    kind: dir
    path: "{ext.root}/train"
    children: [a.json]
  data.val:
    kind: dir
    path: "{ext.root}/val"
    children: [a.json]
  pkg.present:
    kind: python_package
    module: json
  pkg.absent:
    kind: python_package
    module: definitely_not_a_real_module_xyz
artifacts:
  f.final:
    path: "{runs}/f/{codec}/seed-{seed}/final.pt"
    kind: torch_checkpoint
    dimensions: [codec, seed]
    min_bytes: 10
  f.metrics:
    path: "{runs}/f/{codec}/seed-{seed}/metrics.json"
    kind: json
    dimensions: [codec, seed]
  eval.metrics:
    path: "{runs}/eval/{codec}/seed-{seed}/metrics.json"
    kind: json
    dimensions: [codec, seed]
experiments:
  f:
    stage: 1
    dimensions:
      codec: [a, b]
      seed: "$seeds"
    requires:
      - asset: data.train
      - asset: pkg.present
    produces: [f.final, f.metrics]
    runner: null
  g:
    stage: 2
    dimensions:
      codec: [a, b]
      seed: "$seeds"
    requires:
      - artifact: f.final
        match: same
      - asset: data.val
    produces: [eval.metrics]
    runner: null
  h:
    stage: 3
    dimensions:
      codec: [a, b]
    requires:
      - asset: "data.{codec}"
    produces: []
    runner: null
"""

RUN = """
schema_version: 1
seed:
  base: 100
  count: 2
selection: [f]
paths:
  runs: runs
  artifacts: artifacts
  cache: cache
  reports: reports
  logs: logs
external:
  root: '{root}'
options:
  require_gpu: false
  min_free_gb: 0
"""


def write_catalog(root: Path) -> Path:
    path = root / "catalog.yaml"
    path.write_text(CATALOG, encoding="utf-8")
    return path


def write_run(root: Path, external: Path, selection: str = "f") -> Path:
    path = root / "run.yaml"
    text = RUN.replace("{root}", str(external)).replace("selection: [f]",
                                                       f"selection: [{selection}]")
    path.write_text(text, encoding="utf-8")
    return path


def fake_checkpoint(path: Path, size_pad: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.pkl", b"\x80\x02}q\x00.")
        archive.writestr("byteorder", b"little")
        if size_pad:
            archive.writestr("pad", b"x" * size_pad)


def fake_report() -> CheckReport:
    return CheckReport(items=[
        CheckItem("data.train", "asset", "ok", "ok"),
        CheckItem("data.val", "asset", "ok", "ok"),
        CheckItem("pkg.present", "package", "ok", "ok"),
        CheckItem("pkg.absent", "package", "error", "missing"),
    ])


def test_config_expands_seeds_and_paths(tmp_path, cleanroom_tmp):
    catalog = write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp)
    config = load_config(run)
    assert config.seeds() == (100, 101)
    assert config.selection == ("f",)
    assert config.paths.runs == (tmp_path / "runs").resolve()
    assert config.external["root"] == str(cleanroom_tmp.resolve())
    loaded = load_catalog(catalog)
    assert set(loaded.experiments) == {"f", "g", "h"}


def test_catalog_rejects_unknown_artifact(tmp_path):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("""
schema_version: 1
assets: {}
artifacts:
  a:
    path: "{runs}/a.json"
    kind: json
    dimensions: []
experiments:
  e:
    dimensions: {}
    requires:
      - artifact: missing
    produces: [a]
    runner: null
""", encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog(catalog)


def test_catalog_rejects_cycle(tmp_path):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("""
schema_version: 1
assets: {}
artifacts:
  a:
    path: "{runs}/a.json"
    kind: json
    dimensions: []
  b:
    path: "{runs}/b.json"
    kind: json
    dimensions: []
experiments:
  first:
    dimensions: {}
    requires:
      - artifact: b
    produces: [a]
    runner: null
  second:
    dimensions: {}
    requires:
      - artifact: a
    produces: [b]
    runner: null
""", encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog(catalog)


def test_expand_jobs_selection_and_selector(tmp_path, cleanroom_tmp):
    write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp, "f")
    config = load_config(run)
    catalog = load_catalog(tmp_path / "catalog.yaml")
    jobs = expand_jobs(config, catalog)
    assert len(jobs) == 4
    assert {job.selector["codec"] for job in jobs} == {"a", "b"}
    assert {job.selector["seed"] for job in jobs} == {"100", "101"}
    assert all(job.runner is None for job in jobs)


def test_plan_configured_then_blocked_downstream(tmp_path, cleanroom_tmp):
    write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp, "f,g")
    config = load_config(run)
    catalog = load_catalog(tmp_path / "catalog.yaml")
    jobs = expand_jobs(config, catalog)
    plan = build_plan(jobs, config, catalog, fake_report())
    f_jobs = [job for job in plan.jobs if job.experiment == "f"]
    g_jobs = [job for job in plan.jobs if job.experiment == "g"]
    assert all(job.status == "configured" for job in f_jobs)
    assert all(job.status == "blocked" for job in g_jobs)
    assert any("configured" in message for job in g_jobs
               for message in job.missing)


def test_plan_done_and_downstream_configured(tmp_path, cleanroom_tmp):
    write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp, "f,g")
    config = load_config(run)
    catalog = load_catalog(tmp_path / "catalog.yaml")
    jobs = expand_jobs(config, catalog)
    for job in jobs:
        if job.experiment != "f":
            continue
        final = job.produces[0]
        fake_checkpoint(final.path, size_pad=64)
        metrics = job.produces[1]
        metrics.path.parent.mkdir(parents=True, exist_ok=True)
        metrics.path.write_text("{}", encoding="utf-8")
    plan = build_plan(jobs, config, catalog, fake_report())
    assert all(job.status == "done" for job in plan.jobs
               if job.experiment == "f")
    assert all(job.status == "configured" for job in plan.jobs
               if job.experiment == "g")


def test_plan_missing_asset_blocks(tmp_path, cleanroom_tmp):
    write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp, "f")
    config = load_config(run)
    catalog = load_catalog(tmp_path / "catalog.yaml")
    jobs = expand_jobs(config, catalog)
    report = fake_report()
    report.by_id()["data.train"].status = "error"
    plan = build_plan(jobs, config, catalog, report)
    assert all(job.status == "blocked" for job in plan.jobs)
    assert any("data.train" in message for job in plan.jobs
               for message in job.missing)


def test_missing_runner_is_configured(tmp_path, cleanroom_tmp):
    write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp, "f")
    config = load_config(run)
    catalog = load_catalog(tmp_path / "catalog.yaml")
    jobs = expand_jobs(config, catalog)
    plan = build_plan(jobs, config, catalog, fake_report())
    assert plan.counts()["configured"] == 4


def test_self_check_fake_assets(tmp_path, cleanroom_tmp):
    catalog_path = tmp_path / "catalog.yaml"
    catalog_path.write_text("""
schema_version: 1
assets:
  data.train:
    kind: json_glob
    path: "{ext.root}/train/*.json"
    min_items: 1
    sample: 1
    expect: dict
  pkg.present:
    kind: python_package
    module: json
artifacts: {}
experiments:
  e:
    dimensions: {}
    requires:
      - asset: data.train
      - asset: pkg.present
    produces: []
    runner: null
""", encoding="utf-8")
    run_path = tmp_path / "run.yaml"
    run_path.write_text(f"""
schema_version: 1
seed: {{base: 1, count: 1}}
selection: [e]
paths:
  runs: runs
  artifacts: artifacts
  cache: cache
  reports: reports
  logs: logs
external:
  root: '{cleanroom_tmp}'
options:
  min_free_gb: 0
""", encoding="utf-8")
    config = load_config(run_path)
    catalog = load_catalog(catalog_path)
    report = run_self_check(config, catalog, required_asset_ids={"data.train"},
                            require_gpu=False, required_gpu_gb=0)
    assert report.ok()
    assert report.by_id()["data.train"].status == "ok"
    assert report.by_id()["pkg.present"].status == "ok"


def test_cli_plan_json(tmp_path, cleanroom_tmp, capsys):
    from main import main

    write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp, "f")
    code = main(["--config", str(run),
                 "--catalog", str(tmp_path / "catalog.yaml"),
                 "--base-dir", str(tmp_path),
                 "--no-write", "--json"])
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert code == 0
    assert payload["plan"]["summary"]["configured"] == 4
    assert payload["checks"]["ok"] is True


def test_repository_catalog_plans_three_f_models():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    jobs = expand_jobs(config, catalog)
    assert len(jobs) == 9
    assert all(job.experiment == "f_nmse" for job in jobs)
    assert {job.selector["codec"] for job in jobs} == {
        "dinov2s", "dinov3l", "siglip2l"}


def test_f_nmse_params_merge():
    from ldclean.experiments.f_nmse import _params
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    job = expand_jobs(config, catalog)[0]
    ctx = RunnerContext(
        job=job, config=config, catalog=catalog, checks=CheckReport(),
        run_dir=root / "runs" / "test", log_path=root / "runs" / "test" / "x.log")
    params = _params(ctx)
    assert params["data"]["stride"] == 4
    assert params["train"]["epochs"] == 3
    assert params["train"]["batch"] == 32
    assert params["model"]["depth"] == 6


def test_eval_single_step_predict_positions_no_grad():
    import torch

    from ldclean.experiments.eval_single_step import _predict_positions

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, history, return_all=False):
            assert return_all
            return history * self.scale

    latents = torch.zeros(2, 8, 1, 2, 2)
    predicted = _predict_positions(Model(), latents, batch=1, device="cpu")
    assert predicted.shape == (2, 5, 1, 2, 2)
    assert not predicted.requires_grad


def test_eval_single_step_params_merge():
    from ldclean.experiments.eval_single_step import _params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    job = Job(experiment="eval_single_step",
              selector={"codec": "dinov2s", "seed": "20261203"},
              key="eval_single_step[codec=dinov2s,seed=20261203]", stage=2)
    ctx = RunnerContext(
        job=job, config=config, catalog=catalog, checks=CheckReport(),
        run_dir=root / "runs" / "test", log_path=root / "runs" / "test" / "x.log")
    params = _params(ctx)
    assert params["data"]["clips"] == 256
    assert params["eval"]["bootstrap_draws"] == 1000
    assert params["eval"]["device"] == "cuda"


def test_rollout_params_merge():
    from ldclean.experiments.rollout import params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    for experiment in ("rollout_latent", "rollout_pixel"):
        job = Job(experiment=experiment,
                  selector={"codec": "dinov2s", "seed": "20261203"},
                  key=f"{experiment}[codec=dinov2s,seed=20261203]", stage=2)
        ctx = RunnerContext(
            job=job, config=config, catalog=catalog, checks=CheckReport(),
            run_dir=root / "runs" / "test",
            log_path=root / "runs" / "test" / "x.log")
        merged = params(ctx, experiment)
        assert merged["data"]["clips"] == 256
        assert merged["eval"]["batch"] == 32
        assert merged["eval"]["device"] == "cuda"


def test_rollout_policies_feed_back_correctly():
    import torch

    from ldclean.eval.rollout import latent_rollout, pixel_rollout

    class Model:
        def __call__(self, history):
            return history[:, -1] + 1.0

    class Codec:
        def decode(self, latents):
            return latents[:, :3].repeat_interleave(4, -2).repeat_interleave(
                4, -1)

        def encode(self, frames):
            pooled = frames[:, :1].reshape(
                len(frames), 1, 2, 4, 2, 4).mean((3, 5))
            return pooled.repeat(1, 4, 1, 1)

    history = torch.zeros(2, 3, 4, 2, 2)
    out = latent_rollout(Model(), history, 5)
    assert out.shape == (2, 5, 4, 2, 2)
    assert torch.allclose(out[:, 0], torch.ones(2, 4, 2, 2))
    assert torch.allclose(out[:, 4], torch.full((2, 4, 2, 2), 5.0))

    preds, frames, feedback = pixel_rollout(
        Model(), Codec(), history, 2, decode_chunk=1, encode_chunk=1)
    assert preds.shape == (2, 2, 4, 2, 2)
    assert frames.shape == (2, 2, 3, 8, 8)
    assert feedback.shape == (2, 2, 4, 2, 2)
    assert torch.allclose(frames[:, 0].float(),
                          Codec().decode(preds[:, 0]))
    assert torch.allclose(preds[:, 1], feedback[:, 0] + 1.0)


def test_rollout_initial_history_is_three_frames():
    import torch

    from ldclean.experiments.rollout import initial_history

    latents = torch.arange(2 * 8 * 4 * 2 * 2).reshape(2, 8, 4, 2, 2)
    history = initial_history(latents)
    assert history.shape == (2, 3, 4, 2, 2)
    assert torch.equal(history, latents[:, :3])


def test_rollout_summary_has_feedback_fields():
    import numpy as np
    import torch

    from ldclean.eval.rollout import (
        FEEDBACK_KEYS,
        ROW_KEYS,
        ROW_META,
        accumulate_rows,
        latent_rollout,
        summarize,
    )

    class Model:
        def __call__(self, history):
            return history[:, -1] + 0.1

    latents = torch.rand(2, 8, 4, 2, 2)
    real = torch.rand(2, 8, 3, 8, 8)
    preds = latent_rollout(Model(), latents[:, :7], 5)
    frames = torch.rand(2, 5, 3, 8, 8).half()
    rows: dict[str, list[object]] = {
        key: [] for key in ROW_META + ROW_KEYS}
    accumulate_rows(
        rows, preds=preds, feedback=None, frames=frames,
        latents=latents, real=real, valid=np.ones((2, 5), dtype=bool),
        videos=[0, 1], sigma=torch.ones(4))
    summary = summarize(rows, 5, draws=10, seed=0)
    assert summary["overall"]["n"] == 10
    assert summary["steps"]["0"]["nmse"]["value"] is not None

    pixel_rows: dict[str, list[object]] = {
        key: [] for key in ROW_META + ROW_KEYS + FEEDBACK_KEYS}
    accumulate_rows(
        pixel_rows, preds=preds, feedback=preds + 0.01, frames=frames,
        latents=latents, real=real, valid=np.ones((2, 5), dtype=bool),
        videos=[0, 1], sigma=torch.ones(4))
    pixel = summarize(pixel_rows, 5, draws=10, seed=0)
    assert pixel["overall"]["feedback_cos"]["value"] is not None
    assert pixel["overall"]["feedback_ratio"]["value"] is not None


def test_probe_params_merge():
    from ldclean.experiments.probe_common import params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    cases = (
        ("probe_roundtrip", "probe",
         {"reference": "roundtrip", "steps": [2.0, 8.0, 32.0]},
         {"reference", "steps"}),
        ("probe_optimize", "optimize",
         {"objective": "pixel", "steps": 50, "lr": 0.01, "chunk": 8},
         {"objective", "steps", "lr", "chunk"}),
    )
    for experiment, section, defaults, allowed in cases:
        job = Job(experiment=experiment, selector={"codec": "dinov2s"},
                  key=f"{experiment}[codec=dinov2s]", stage=2)
        ctx = RunnerContext(
            job=job, config=config, catalog=catalog, checks=CheckReport(),
            run_dir=root / "runs" / "test",
            log_path=root / "runs" / "test" / "x.log")
        merged, values, common = params(
            ctx, experiment, section, defaults, allowed)
        assert merged["data"]["clips"] == 16
        assert common["layers"] == [6, 12, 18, 24, 27]
        assert common["bootstrap_draws"] == 1000
        assert values is not None


def test_decoder_feature_distance_capture():
    import torch

    from ldclean.eval.features import DecoderFeatureDistance

    class FakeLayer(torch.nn.Module):
        def forward(self, x):
            return (x + 1.0,)

    class FakeDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder_layers = torch.nn.ModuleList(
                [FakeLayer() for _ in range(28)])

    class FakeModel:
        def __init__(self):
            self.decoder = FakeDecoder()

    class FakeCodec:
        def __init__(self):
            self.model = FakeModel()

        def decode(self, latents):
            batch, channels, _, _ = latents.shape
            tokens = latents.flatten(2).transpose(1, 2)
            cls = torch.zeros(batch, 1, channels)
            hidden = torch.cat([cls, tokens], dim=1)
            for layer in self.model.decoder.decoder_layers:
                hidden = layer(hidden)[0]
            return hidden

    distance = DecoderFeatureDistance(FakeCodec())
    reference = distance.capture(torch.zeros(2, 3, 2, 2))
    other = distance.capture(torch.full((2, 3, 2, 2), 0.5))
    assert float(distance(reference, reference)) == 0.0
    assert float(distance(other, reference)) > 0.0
    assert set(reference) == {6, 12, 18, 24, 27}


def test_decoder_params_merge():
    from ldclean.experiments.decoder import params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    for experiment, alpha, lpips in (
            ("decoder_recon", 0.0, 0.0),
            ("decoder_idem", 1.0, 0.0),
            ("decoder_perc", 0.0, 0.1),
            ("decoder_perc_idem", 1.0, 0.1)):
        job = Job(experiment=experiment,
                  selector={"codec": "dinov2s", "seed": "20261203"},
                  key=f"{experiment}[codec=dinov2s,seed=20261203]", stage=3)
        ctx = RunnerContext(
            job=job, config=config, catalog=catalog, checks=CheckReport(),
            run_dir=root / "runs" / "test",
            log_path=root / "runs" / "test" / "x.log")
        merged = params(ctx, experiment)
        assert merged["data"]["train_clips"] == 1000
        assert merged["train"]["batch"] == 32
        assert merged["train"]["alpha"] == alpha
        assert merged["train"]["lpips_weight"] == lpips
        assert merged["train"]["perceptual"] == (
            "alexnet" if lpips else "none")
        assert merged["train"]["lr"] == 3e-5
        if lpips:
            assert merged["train"]["micro_batch"] == 8


def test_extended_arms_expand_in_catalog():
    from dataclasses import replace

    from ldclean.experiments.f_nmse import ARM_SPECS
    from ldclean.planner import expand_jobs

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    f_arms = ("f_pixel", "f_pixel_ft", "f_roundtrip",
              "f_roundtrip_ft", "f_nmse_ft", "f_mixed_ft")
    f_config = replace(config, selection=f_arms)
    f_jobs = expand_jobs(f_config, catalog)
    assert len(f_jobs) == len(f_arms) * 3 * 3
    for job in f_jobs:
        assert job.experiment in f_arms
        assert job.runner == "ldclean.experiments.f_nmse:run"
    assert set(ARM_SPECS) == {"F0", "F1", "F2", "F3", "F4", "F5", "F6"}

    d_config = replace(config, selection=(
        "decoder_perc", "decoder_perc_idem"))
    d_jobs = expand_jobs(d_config, catalog)
    assert len(d_jobs) == 2 * 3 * 3
    assert {job.experiment for job in d_jobs} == {
        "decoder_perc", "decoder_perc_idem"}

    h_config = replace(config, selection=(
        "handoff_p1_d3", "handoff_p1_d4", "handoff_p2_d4", "handoff_p3_d3"))
    h_jobs = expand_jobs(h_config, catalog)
    assert len(h_jobs) == 4 * 9 * 3
    assert {job.experiment for job in h_jobs} == {
        "handoff_p1_d3", "handoff_p1_d4", "handoff_p2_d4", "handoff_p3_d3"}


def test_f_arm_params_merge():
    from ldclean.experiments.f_nmse import _params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    cases = {
        "f_nmse": ("F0", 3, 6e-4),
        "f_pixel": ("F1", 3, 6e-4),
        "f_pixel_ft": ("F2", 1, 1e-4),
        "f_roundtrip": ("F3", 3, 6e-4),
        "f_roundtrip_ft": ("F4", 1, 1e-4),
        "f_nmse_ft": ("F5", 1, 1e-4),
        "f_mixed_ft": ("F6", 1, 1e-4),
    }
    for experiment, (arm, epochs, lr) in cases.items():
        job = Job(
            experiment=experiment,
            selector={"codec": "dinov2s", "seed": "20261203"},
            key=f"{experiment}[codec=dinov2s,seed=20261203]", stage=1)
        ctx = RunnerContext(
            job=job, config=config, catalog=catalog, checks=CheckReport(),
            run_dir=root / "runs" / "test",
            log_path=root / "runs" / "test" / "x.log")
        merged = _params(ctx)
        assert merged["arm"] == arm
        assert merged["train"]["epochs"] == epochs
        assert merged["train"]["lr"] == lr
        assert merged["train"]["lpips_weight"] == 0.1


def test_channel_std_returns_normal_tensor():
    import numpy as np
    import torch

    from ldclean.training.latents import channel_std

    class Codec:
        channels = 1
        hw = 2
        device = "cpu"

        def encode(self, frames):
            return torch.zeros(len(frames), 1, 2, 2)

    def load_group(plan, size=4):
        return np.zeros((len(plan), 8, size, size, 3), dtype=np.uint8)

    sigma = channel_std(Codec(), [object(), object()], load_group,
                        encode_batch=1, frame_batch=1, size=4)
    assert not torch.is_inference(sigma)
    assert sigma.shape == (1,)


def test_f_pixel_terms_match_attached_loss_and_gradient():
    import torch

    from ldclean.eval.features import DecoderFeatureDistance
    from ldclean.experiments.f_nmse import _pixel_terms
    from ldclean.training.latents import masked_nmse

    class Codec:
        def __init__(self):
            self.model = torch.nn.Module()
            self.model.decoder = torch.nn.Module()
            self.model.decoder.decoder_layers = torch.nn.ModuleList([
                torch.nn.Tanh(), torch.nn.Sigmoid(),
            ])
            self.decodes = 0

        def decode(self, latents):
            self.decodes += 1
            tokens = latents.flatten(2).transpose(1, 2)
            tokens = torch.cat((tokens[:, :1], tokens), dim=1)
            for layer in self.model.decoder.decoder_layers:
                tokens = layer(tokens)
            return tokens[:, 1:, :3].transpose(1, 2).reshape(-1, 3, 2, 2)

        def encode_grad(self, frames):
            return torch.cat((frames, frames.mean(dim=1, keepdim=True)), dim=1)

    torch.manual_seed(0)
    source = torch.randn(2, 4, 4, 2, 2)
    target_latent = torch.randn(2, 3, 4, 2, 2)
    target_pixels = torch.rand(2, 3, 3, 2, 2)
    keep = torch.tensor([[True, True, False], [True, True, True]])
    sigma = torch.tensor([0.4, 0.6, 0.8, 1.0])
    beta, accum, chunk = 0.1, 4, 2
    codec = Codec()
    distance = DecoderFeatureDistance(codec, layers=(0, 1), weights=(0.4, 0.6))

    for mode in ("pixel_perc", "roundtrip_perc", "mixed"):
        weight = torch.nn.Parameter(torch.ones(4, 1, 1))
        pred = (source * weight)[:, 1:]
        l1_ref = pred.new_zeros(())
        perc_ref = pred.new_zeros(())
        for z_pred, z_target, x_target in zip(
                pred[keep].split(chunk), target_latent[keep].split(chunk),
                target_pixels[keep].split(chunk)):
            scale = len(z_pred) / int(keep.sum())
            image = codec.decode(z_pred).float().clamp(0, 1)
            feat_input = codec.encode_grad(image) if mode == "roundtrip_perc" else z_pred
            l1_ref = l1_ref + scale * (image - x_target).abs().mean()
            perc_ref = perc_ref + scale * distance(
                distance.capture(feat_input), distance.capture(z_target))
        loss_ref = l1_ref + beta * perc_ref
        if mode == "mixed":
            loss_ref = loss_ref + masked_nmse(pred, target_latent, keep, sigma)
        (loss_ref / accum).backward()
        grad_ref = weight.grad.clone()
        weight.grad = None

        codec.decodes = 0
        pred = (source * weight)[:, 1:]
        l1, perc, grad = _pixel_terms(
            codec, distance, pred, target_latent, target_pixels, keep,
            mode=mode, beta=beta, decode_chunk=chunk)
        assert codec.decodes == (9 if mode == "roundtrip_perc" else 6)
        torch.testing.assert_close(l1, l1_ref.detach())
        torch.testing.assert_close(perc, perc_ref.detach())
        assert not l1.requires_grad and not perc.requires_grad and not grad.requires_grad
        assert torch.count_nonzero(grad[~keep]) == 0
        if mode == "mixed":
            nmse_loss = masked_nmse(pred, target_latent, keep, sigma)
            torch.autograd.backward((pred, nmse_loss / accum), (grad / accum, None))
        else:
            pred.backward(grad / accum)
        torch.testing.assert_close(weight.grad, grad_ref)

    codec.decodes = 0
    result = _pixel_terms(
        codec, distance, pred, target_latent, target_pixels, torch.zeros_like(keep),
        mode="pixel_perc", beta=beta, decode_chunk=chunk)
    assert codec.decodes == 0
    assert all(torch.count_nonzero(value) == 0 for value in result)


def test_decoder_arm_loss_settings_are_fixed():
    from dataclasses import replace

    import pytest

    from ldclean.errors import ExecutionError
    from ldclean.experiments.decoder import params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    bad = replace(config, experiment_params={
        "decoder_perc": {"train": {"lpips_weight": 0.0}}})
    job = Job(experiment="decoder_perc",
              selector={"codec": "dinov2s", "seed": "20261203"},
              key="decoder_perc[codec=dinov2s,seed=20261203]", stage=3)
    ctx = RunnerContext(
        job=job, config=bad, catalog=catalog, checks=CheckReport(),
        run_dir=root / "runs" / "test",
        log_path=root / "runs" / "test" / "x.log")
    with pytest.raises(ExecutionError, match="does not match"):
        params(ctx, "decoder_perc")


def test_perceptual_alexnet_forward():
    import torch

    from ldclean.training.perceptual import AlexNetLPIPS, resolve_weights_path

    weight_path = resolve_weights_path()
    if not weight_path.is_file():
        pytest.skip(
            "AlexNet LPIPS weights not provided; see docs/assets.md")
    model = AlexNetLPIPS(weight_path, device="cpu")
    image = torch.rand(2, 3, 64, 64)
    target = torch.rand(2, 3, 64, 64)
    value = model(image, target)
    assert value.ndim == 0
    assert torch.isfinite(value)
    assert float(model(image, image)) == 0.0


def test_relative_mse_zero_and_positive():
    import torch

    from ldclean.training.decoders import relative_mse

    target = torch.ones(2, 3, 2, 2)
    assert float(relative_mse(target, target)) == 0.0
    assert float(relative_mse(torch.zeros_like(target), target)) > 0.0


def test_execute_reports_unimplemented(tmp_path, cleanroom_tmp):
    from ldclean.runner import execute_plan

    write_catalog(tmp_path)
    run = write_run(tmp_path, cleanroom_tmp, "f")
    config = load_config(run, base_dir=tmp_path)
    catalog = load_catalog(tmp_path / "catalog.yaml")
    jobs = expand_jobs(config, catalog)
    plan = build_plan(jobs, config, catalog, fake_report())
    report = execute_plan(plan, config, catalog, fake_report())
    assert len(report.records) == 4
    assert all(record.status == "unimplemented" for record in report.records)
    assert (config.run_dir / "execution.json").exists()


def test_handoff_params_merge():
    from ldclean.experiments.handoff import params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    for experiment in ("handoff_p1_old", "handoff_p1_a0",
                       "handoff_p1_a1", "handoff_p2_a1",
                       "handoff_p3_a0", "handoff_p1_d3",
                       "handoff_p1_d4", "handoff_p2_d4",
                       "handoff_p3_d3"):
        job = Job(
            experiment=experiment,
            selector={"giver": "dinov2s", "receiver": "dinov3l",
                      "seed": "20261203"},
            key=f"{experiment}[giver=dinov2s,receiver=dinov3l,"
                f"seed=20261203]", stage=4)
        ctx = RunnerContext(
            job=job, config=config, catalog=catalog, checks=CheckReport(),
            run_dir=root / "runs" / "test",
            log_path=root / "runs" / "test" / "x.log")
        merged = params(ctx, experiment)
        assert merged["data"]["clips"] == 256
        assert merged["eval"]["prefix"] == 1
        assert merged["eval"]["batch"] == 16
        assert merged["eval"]["device"] == "cuda"


def test_handoff_collect_rows_uses_actual_history():
    import numpy as np
    import torch

    from ldclean.experiments.handoff import _collect_rows, _new_rows

    channels, hw = 4, 2
    latents = torch.zeros(1, 8, channels, hw, hw)
    latents[0, 3] = 1.0
    latents[0, 4] = 2.0
    real = torch.zeros(1, 8, 3, 4, 4)
    real[0, 3] = 0.25
    real[0, 4] = 0.5
    preds = torch.full((1, 1, channels, hw, hw), 1.5)
    feedback = preds + 0.1
    previous = torch.full_like(preds, 3.0)
    frames = torch.full((1, 1, 3, 4, 4), 0.5)
    rows = _new_rows()
    _collect_rows(
        rows, preds=preds, feedback=feedback, previous=previous,
        frames=frames, latents=latents, real=real,
        valid=np.ones((1, 5), dtype=bool), scenes=[10001],
        clip_start=0, sigma=torch.ones(channels), offset=1, start_p=1)
    assert rows["position"] == [1]
    assert rows["t"] == [4]
    assert rows["clip"] == [0]
    assert rows["latent_mse"] and rows["latent_mse"][0] > 0
    # source is 1.0 and target is 2.0, so the real step is +1.  The actual
    # history is 3.0, so the generated step points backwards.
    assert rows["step_cos_generated"][0] < 0
    assert rows["step_cos_realprev"][0] > 0
    assert abs(rows["feedback_latent_mse"][0] - 0.01) < 1e-6


def test_handoff_compare_reports_ratios():
    from ldclean.experiments.handoff import _compare

    def step(value):
        return {
            "n": 1,
            "latent_mse": {"value": value},
            "copy_latent_mse": {"value": 4.0},
            "nmse": {"value": value},
            "l1": {"value": value},
            "psnr": {"value": 10.0 + value},
        }

    cross = {"steps": {"1": step(2.0)}, "overall": step(2.0)}
    self_ = {"steps": {"1": step(1.0)}, "overall": step(1.0)}
    result = _compare(cross, self_, range(1, 2))
    entry = result["steps"]["1"]
    assert entry["t"] == 4
    assert entry["latent_mse_ratio"] == 2.0
    assert entry["nmse_ratio"] == 2.0
    assert entry["l1_ratio"] == 2.0
    assert entry["psnr_delta"] == 1.0
    assert entry["mse_over_copy"] == 0.5
    assert result["overall"]["latent_mse_ratio"] == 2.0


def test_handoff_paired_bootstrap():
    from ldclean.experiments.handoff import _paired_compare

    cross_rows = {
        "clip": [0, 1], "position": [1, 1], "video": [0, 0],
        "latent_mse": [2.0, 4.0], "nmse": [2.0, 4.0],
        "l1": [0.2, 0.4], "psnr": [20.0, 24.0],
    }
    self_rows = {
        "clip": [0, 1], "position": [1, 1], "video": [0, 0],
        "latent_mse": [1.0, 2.0], "nmse": [1.0, 2.0],
        "l1": [0.1, 0.2], "psnr": [10.0, 14.0],
    }
    result = _paired_compare(
        cross_rows, self_rows, range(1, 2), draws=20, seed=0)
    entry = result["steps"]["1"]
    assert entry["n"] == 2
    assert entry["latent_mse_ratio"]["value"] == 2.0
    assert entry["psnr_delta"]["value"] == 10.0


def test_handoff_runners_are_registered():
    from ldclean.catalog import load_catalog

    root = Path(__file__).resolve().parents[1]
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    expected = {
        "handoff_p1_old": "ldclean.experiments.handoff_p1_old:run",
        "handoff_p1_a0": "ldclean.experiments.handoff_p1_a0:run",
        "handoff_p1_a1": "ldclean.experiments.handoff_p1_a1:run",
        "handoff_p2_a1": "ldclean.experiments.handoff_p2_a1:run",
        "handoff_p3_a0": "ldclean.experiments.handoff_p3_a0:run",
        "handoff_p1_d3": "ldclean.experiments.handoff_p1_d3:run",
        "handoff_p1_d4": "ldclean.experiments.handoff_p1_d4:run",
        "handoff_p2_d4": "ldclean.experiments.handoff_p2_d4:run",
        "handoff_p3_d3": "ldclean.experiments.handoff_p3_d3:run",
    }
    for experiment, runner in expected.items():
        spec = catalog.experiments[experiment]
        assert spec.runner == runner
        assets = {item.ref for item in spec.requires
                  if item.kind == "asset"}
        assert "pkg.opencv" in assets


def test_audit_and_robustness_params_merge():
    from ldclean.experiments.audit_codecs import params as audit_params
    from ldclean.experiments.robustness import params as robust_params
    from ldclean.planner import Job
    from ldclean.runner import RunnerContext

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "run.yaml", base_dir=root)
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    audit_job = Job(
        experiment="audit_codecs", selector={"codec": "dinov2s"},
        key="audit_codecs[codec=dinov2s]", stage=0)
    audit_ctx = RunnerContext(
        job=audit_job, config=config, catalog=catalog, checks=CheckReport(),
        run_dir=root / "runs" / "test",
        log_path=root / "runs" / "test" / "x.log")
    audit = audit_params(audit_ctx)
    assert audit["data"]["clips"] == 64
    assert audit["data"]["select"] == 4
    assert audit["eval"]["device"] == "cuda"

    robust_job = Job(
        experiment="robustness",
        selector={"codec": "dinov2s", "seed": "20261203"},
        key="robustness[codec=dinov2s,seed=20261203]", stage=4)
    robust_ctx = RunnerContext(
        job=robust_job, config=config, catalog=catalog, checks=CheckReport(),
        run_dir=root / "runs" / "test",
        log_path=root / "runs" / "test" / "x.log")
    robust = robust_params(robust_ctx)
    assert robust["data"]["clips"] == 64
    assert robust["eval"]["jpeg_qualities"] == [90, 75, 50]
    assert robust["eval"]["quant_bits"] == [8, 6, 4]


def test_audit_natural_npz_loader(tmp_path):
    import numpy as np

    from ldclean.experiments.audit_codecs import load_natural_frames

    frames = np.zeros((4, 256, 256, 3), dtype=np.uint8)
    path = tmp_path / "frames.npz"
    np.savez(path, frames=frames)
    loaded = load_natural_frames(path, 256, 2)
    assert loaded.shape == (2, 256, 256, 3)
    assert loaded.dtype == np.uint8


def test_audit_pick_clips_prefers_motion():
    import numpy as np
    import torch

    from ldclean.data.clevrer import ClipSpec
    from ldclean.experiments.audit_codecs import pick_clips

    real = torch.zeros(2, 8, 3, 4, 4)
    real[1, 1:] = 1.0
    plan = [
        ClipSpec(split="validation", scene=10000, start=0, stride=4,
                 index=0, video=Path("a.mp4"), root=Path(".")),
        ClipSpec(split="validation", scene=10001, start=0, stride=4,
                 index=1, video=Path("b.mp4"), root=Path(".")),
    ]
    chosen, motion = pick_clips(real, plan, np.ones((2, 5), dtype=bool), 2)
    assert chosen == [1, 0]
    assert motion[1] > motion[0]


def test_robustness_quantize_and_summary():
    import torch

    from ldclean.experiments.robustness import (
        _latent_error,
        _motion_bins,
        _quantize,
        _summary,
    )

    z = torch.randn(2, 3, 2, 2)
    quantized = _quantize(z, 8)
    assert quantized.shape == z.shape
    assert float(_latent_error(quantized, z).min()) >= 0
    assert _summary([1.0, 2.0, 3.0])["mean"] == 2.0
    motion, labels = _motion_bins([1.0, 2.0, 3.0, 4.0])
    assert len(motion) == len(labels) == 4
    assert set(labels) <= {"low", "mid", "high"}


def test_audit_and_robustness_are_registered():
    from ldclean.catalog import load_catalog

    root = Path(__file__).resolve().parents[1]
    catalog = load_catalog(root / "configs" / "catalog.yaml")
    assert catalog.experiments["audit_codecs"].runner == \
        "ldclean.experiments.audit_codecs:run"
    assert catalog.experiments["robustness"].runner == \
        "ldclean.experiments.robustness:run"
    assert catalog.assets["audit.natural_videos"].kind == "file"


def test_load_group_parallel_matches_sequential(tmp_path, monkeypatch):
    import numpy as np

    from ldclean.data import clevrer

    starts = clevrer.clip_starts(stride=4)
    plan = []
    index = 0
    for scene in (101, 102, 103):
        video = tmp_path / f"video_{scene}.mp4"
        for start in starts:
            plan.append(clevrer.ClipSpec(
                split="train", scene=scene, start=start, stride=4,
                index=index, video=video, root=tmp_path))
            index += 1

    calls = []

    def fake_decode(path, stride=4, size=256, starts=None):
        calls.append((path.name, tuple(starts)))
        return {
            frame: np.full((size, size, 3), frame % 251, dtype=np.uint8)
            for frame in range(clevrer.RAW_FRAMES)
        }

    monkeypatch.setattr(clevrer, "decode_video", fake_decode)
    serial = clevrer.load_group(plan, stride=4, size=16, workers=1)
    parallel = clevrer.load_group(plan, stride=4, size=16, workers=4)
    assert np.array_equal(serial, parallel)
    assert serial.shape == (len(plan), clevrer.FRAMES, 16, 16, 3)
    assert len(calls) == 2 * 3
    assert all(name.startswith("video_") for name, _ in calls)


def test_decode_worker_count_caps_at_12():
    import os

    from ldclean.data import clevrer

    limit = min(clevrer.MAX_DECODE_WORKERS, os.cpu_count() or 1, 1000)
    assert clevrer.MAX_DECODE_WORKERS == 12
    assert clevrer._decode_worker_count(None, 1000) == limit
    assert clevrer._decode_worker_count(64, 1000) == limit
    assert clevrer._decode_worker_count(3, 1000) == min(3, limit)
    with pytest.raises(ValueError):
        clevrer._decode_worker_count(0, 1000)


def test_clip_event_positions_and_masks():
    from ldclean.data.clevrer import (
        ClipSpec,
        clip_event_positions,
        clip_is_clean,
        enter_loss_mask,
    )

    clip = ClipSpec(
        split="train", scene=1, start=0, stride=4, index=0,
        video=Path("video.mp4"), root=Path("."))

    base = _event_annotation([True] * 128)
    assert clip_event_positions(clip, base) == {
        "collision": (), "enter": (), "exit": ()}
    assert clip_is_clean(clip, base)
    assert enter_loss_mask(clip, base).tolist() == [True] * 5

    late_collision = _event_annotation([True] * 128, (9,))
    assert clip_event_positions(clip, late_collision)["collision"] == (3,)
    assert clip_is_clean(clip, late_collision)

    early_collision = _event_annotation([True] * 128, (8,))
    assert clip_event_positions(clip, early_collision)["collision"] == (2,)
    assert not clip_is_clean(clip, early_collision)

    enter4 = _event_annotation([False] * 13 + [True] * 115)
    assert clip_event_positions(clip, enter4)["enter"] == (4,)
    assert enter_loss_mask(clip, enter4).tolist() == [
        True, False, False, False, True]
    assert clip_is_clean(clip, enter4)

    enter2 = _event_annotation([False] * 5 + [True] * 123)
    assert clip_event_positions(clip, enter2)["enter"] == (2,)
    assert not clip_is_clean(clip, enter2)

    enter5 = _event_annotation([False] * 17 + [True] * 111)
    assert clip_event_positions(clip, enter5)["enter"] == (5,)
    assert enter_loss_mask(clip, enter5).tolist() == [
        True, True, False, False, False]

    exit3 = _event_annotation([True] * 9 + [False] * 119)
    assert clip_event_positions(clip, exit3)["exit"] == (3,)
    assert clip_is_clean(clip, exit3)
    assert enter_loss_mask(clip, exit3).tolist() == [True] * 5

    # Exits in the first three sampled frames are ignored.
    exit1 = _event_annotation([True] * 4 + [False] * 124)
    assert clip_event_positions(clip, exit1)["exit"] == (1,)
    assert clip_is_clean(clip, exit1)
    assert enter_loss_mask(clip, exit1).tolist() == [True] * 5

    exit2 = _event_annotation([True] * 8 + [False] * 120)
    assert clip_event_positions(clip, exit2)["exit"] == (2,)
    assert clip_is_clean(clip, exit2)
    assert enter_loss_mask(clip, exit2).tolist() == [True] * 5

    # Enter at sampled position 1 still blocks; only position 0 is
    # initialization.
    enter1 = _event_annotation([False] * 4 + [True] * 124)
    assert clip_event_positions(clip, enter1)["enter"] == (1,)
    assert not clip_is_clean(clip, enter1)

    # A transition into the first sampled frame is initialization, not an
    # event.  Use a clip whose first frame is not the video's first frame.
    later_clip = ClipSpec(
        split="train", scene=1, start=32, stride=4, index=0,
        video=Path("video.mp4"), root=Path("."))
    first_enter = _event_annotation([False] * 32 + [True] * 96)
    assert clip_event_positions(later_clip, first_enter)["enter"] == ()
    assert clip_is_clean(later_clip, first_enter)
    first_exit = _event_annotation([True] * 32 + [False] * 96)
    assert clip_event_positions(later_clip, first_exit)["exit"] == ()
    assert clip_is_clean(later_clip, first_exit)


def test_filter_clean_plan(tmp_path, monkeypatch):
    from ldclean.data import clevrer

    def clip(scene, index):
        return clevrer.ClipSpec(
            split="train", scene=scene, start=0, stride=4, index=index,
            video=tmp_path / f"video_{scene}.mp4", root=tmp_path)

    plan = [clip(1, 0), clip(2, 1), clip(3, 2), clip(4, 3), clip(5, 4)]
    annotations = {
        1: _event_annotation([True] * 128),
        2: _event_annotation([True] * 128, (8,)),
        3: _event_annotation([False] * 13 + [True] * 115),
        4: _multi_object_annotation([
            [False] * 9 + [True] * 119,
            [False] * 17 + [True] * 111,
        ]),
        5: _event_annotation([True] * 4 + [False] * 124),
    }
    monkeypatch.setattr(
        clevrer, "load_annotation",
        lambda root, split, scene: annotations[scene])
    filtered = clevrer.filter_clean_plan(plan)
    assert [item.scene for item in filtered] == [1, 3, 5]
    assert [item.index for item in filtered] == [0, 1, 2]
    assert [item.scene for item in clevrer.filter_clean_plan(plan, count=1)] == [1]




