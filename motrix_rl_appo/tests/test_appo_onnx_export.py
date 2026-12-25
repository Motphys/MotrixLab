# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""APPO deployment contracts, independent of simulator or training execution."""

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from motrix_rl_appo.config import AppoCfg, NetworkCfg
from motrix_rl_appo.export import AppoOnnxExporter
from motrix_rl_appo.learner import APPOLearner
from motrix_rl_appo.networks import Actor, EmpiricalNormalization

from motrix_rl import frameworks, runs
from motrix_rl.config import OnnxParityConfig, TaskConfig, TaskMeta
from motrix_rl.deploy.api import OnnxExportRequest, OnnxPolicyExporter


def _request(tmp_path: Path, cfg: AppoCfg) -> tuple[OnnxExportRequest, Actor]:
    # Training devices are not export devices. Export must work on CPU even when
    # a saved run requested a GPU unavailable on the deployment machine.
    cfg.device = "cuda:7"
    cfg.collector_device = "cuda:6"
    learner = APPOLearner(cfg, 5, 7, 3, "cpu")
    actor = learner.actor
    with torch.no_grad():
        for index, parameter in enumerate(actor.parameters()):
            values = torch.linspace(-0.4, 0.6, parameter.numel()).reshape_as(parameter)
            parameter.copy_(values + 0.03 * index)
        if isinstance(actor.obs_normalizer, EmpiricalNormalization):
            actor.obs_normalizer.update(torch.tensor([[-3.0, 1.0, 0.0, 4.0, -2.0], [1.0, 2.0, 6.0, 5.0, 0.0]]))
    # Include real learner state and NumPy's ndarray-containing RNG snapshot:
    # torch.load(weights_only=True) cannot load a complete APPO training file.
    checkpoint = {
        "learner": learner.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.RandomState(17).get_state(),
            "torch": torch.get_rng_state(),
            "cuda": [],
        },
        "seed": 17,
        "iteration": learner.update_count,
    }
    run = runs.create_run_context(
        env_name="appo-export-test",
        rllib="motrix",
        train_backend="torch",
        algo="appo",
        seed=17,
        checkpoint_format="pt",
        runs_root=tmp_path,
    )
    path = run.checkpoint_dir / "checkpoint.pt"
    torch.save(checkpoint, path)
    task_config = TaskConfig(
        task=TaskMeta(env=run.metadata.env_name, rllib="motrix", algo="appo", train_backend="torch"),
        algo=cfg,
    )
    return (
        OnnxExportRequest(
            run=run,
            checkpoint=path,
            task_config=task_config,
            parity=OnnxParityConfig(seed=23, samples=8, atol=1e-5),
        ),
        actor.eval(),
    )


def test_appo_provider_discovers_policy_exporter() -> None:
    provider = frameworks.get_agent_provider("motrix", "appo", "torch")

    assert provider is not None
    exporter = provider.create_policy_exporter()
    assert isinstance(exporter, OnnxPolicyExporter)
    assert isinstance(exporter, AppoOnnxExporter)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("hidden_dims", "activation", "normalize_observations"),
    [([6, 4], "elu", True), ([4], "relu", False), ([7, 6, 4], "tanh", True), ([], "elu", False)],
)
@pytest.mark.parametrize("std_type, dependent", [("log", False), ("scalar", False), ("scalar", True)])
def test_export_matches_checkpoint_actor_mean_for_dynamic_batches(
    tmp_path: Path,
    hidden_dims: list[int],
    activation: str,
    normalize_observations: bool,
    std_type: str,
    dependent: bool,
) -> None:
    import onnx
    import onnxruntime as ort

    cfg = AppoCfg(
        actor=NetworkCfg(
            hidden_dims=hidden_dims,
            activation=activation,
            normalize_observations=normalize_observations,
            init_noise_std=2.5,
            std_type=std_type,
            state_dependent_std=dependent,
        ),
        # Critic architecture and observation size must not affect actor export.
        critic=NetworkCfg(hidden_dims=[9], activation="relu", normalize_observations=False),
    )
    request, actor = _request(tmp_path, cfg)

    artifact = AppoOnnxExporter().export(request)

    assert artifact.report.input_spec.name == "obs"
    assert artifact.report.input_spec.shape == (None, 5)
    assert artifact.report.input_spec.dtype == "float32"
    assert artifact.report.output_spec.name == "actions"
    assert artifact.report.output_spec.shape == (None, 3)
    assert artifact.report.output_spec.dtype == "float32"
    assert artifact.report.parity.samples == request.parity.samples
    assert artifact.report.parity.max_abs_error < 1e-5
    model = onnx.load_model_from_string(artifact.model_bytes)
    onnx.checker.check_model(model)
    properties = {item.key: item.value for item in model.metadata_props}
    assert properties["rllib"] == "motrix"
    assert properties["algo"] == "appo"
    assert properties["train_backend"] == "torch"
    assert properties["env_name"] == request.run.metadata.env_name
    assert properties["obs_dim"] == "5"
    assert properties["action_dim"] == "3"
    assert properties["source_checkpoint"] == str(request.checkpoint)
    session = ort.InferenceSession(artifact.model_bytes, providers=["CPUExecutionProvider"])
    generator = np.random.default_rng(31)
    for batch_size in (1, 4, 11):
        observations = generator.normal(size=(batch_size, 5)).astype(np.float32)
        with torch.inference_mode():
            expected = actor.mean(torch.from_numpy(observations)).numpy()
        actual = session.run(["actions"], {"obs": observations})[0]
        assert actual.shape == (batch_size, 3)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        # Repeated inference is deterministic, not Gaussian sampling.
        np.testing.assert_array_equal(actual, session.run(["actions"], {"obs": observations})[0])
    if normalize_observations:
        with torch.inference_mode():
            unnormalized = actor.mlp(torch.from_numpy(observations))[:, :3].numpy()
        assert not np.allclose(expected, unnormalized, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("checkpoint", [[], {}, {"learner": []}, {"learner": {}}, {"learner": {"actor": []}}])
def test_export_rejects_malformed_checkpoint(tmp_path: Path, checkpoint: dict | list) -> None:
    request, _ = _request(tmp_path, AppoCfg(actor=NetworkCfg(hidden_dims=[6, 4])))
    torch.save(checkpoint, request.checkpoint)

    with pytest.raises(ValueError, match="(?i)APPO.*(checkpoint|learner|actor)"):
        AppoOnnxExporter().export(request)


@pytest.mark.parametrize(
    "bad_state", ["missing_input", "invalid_output", "missing_parameter", "missing_normalizer", "unexpected_parameter"]
)
def test_export_rejects_invalid_actor_state(tmp_path: Path, bad_state: str) -> None:
    request, _ = _request(tmp_path, AppoCfg(actor=NetworkCfg(hidden_dims=[6, 4])))
    checkpoint = torch.load(request.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["learner"]["actor"]
    if bad_state == "missing_input":
        del state["mlp.0.weight"]
    elif bad_state == "invalid_output":
        state["mlp.4.weight"] = torch.zeros(3)
    elif bad_state == "missing_parameter":
        del state["mlp.2.bias"]
    elif bad_state == "missing_normalizer":
        del state["obs_normalizer._std"]
    else:
        state["unexpected.weight"] = torch.zeros(1)
    torch.save(checkpoint, request.checkpoint)

    with pytest.raises(ValueError, match="(?i)APPO.*(actor|checkpoint|config)"):
        AppoOnnxExporter().export(request)


@pytest.mark.parametrize(
    "export_actor_cfg",
    [
        NetworkCfg(hidden_dims=[8]),
        NetworkCfg(hidden_dims=[6, 4], normalize_observations=False),
        # The checkpoint has no GRU weights to match a recurrent declaration.
        NetworkCfg(hidden_dims=[6, 4], gru_hidden_dim=4),
    ],
)
def test_export_rejects_actor_config_incompatible_with_checkpoint(tmp_path: Path, export_actor_cfg: NetworkCfg) -> None:
    request, _ = _request(tmp_path, AppoCfg(actor=NetworkCfg(hidden_dims=[6, 4])))
    request = replace(request, task_config=replace(request.task_config, algo=AppoCfg(actor=export_actor_cfg)))

    with pytest.raises(ValueError, match="(?i)APPO.*(actor|checkpoint|config)"):
        AppoOnnxExporter().export(request)


def test_export_requires_appo_config(tmp_path: Path) -> None:
    request, _ = _request(tmp_path, AppoCfg(actor=NetworkCfg(hidden_dims=[6])))
    request = replace(request, task_config=replace(request.task_config, algo={}))

    with pytest.raises(TypeError, match="AppoCfg"):
        AppoOnnxExporter().export(request)


@pytest.mark.parametrize("dependent", [False, True])
def test_export_gru_matches_mean_step_and_hidden_for_dynamic_batches(tmp_path: Path, dependent: bool) -> None:
    import onnx
    import onnxruntime as ort

    cfg = AppoCfg(
        actor=NetworkCfg(
            hidden_dims=[6, 4],
            gru_hidden_dim=5,
            init_noise_std=2.5,
            state_dependent_std=dependent,
            std_range=(0.2, 50.0) if dependent else None,
        ),
        critic=NetworkCfg(hidden_dims=[9]),
    )
    request, actor = _request(tmp_path, cfg)

    artifact = AppoOnnxExporter().export(request)

    report = artifact.report
    assert report.input_spec.name == "obs" and report.input_spec.shape == (None, 5)
    assert report.output_spec.name == "actions" and report.output_spec.shape == (None, 3)
    assert [(spec.name, spec.shape) for spec in report.extra_inputs] == [("hidden", (None, 5))]
    assert [(spec.name, spec.shape) for spec in report.extra_outputs] == [("next_hidden", (None, 5))]
    assert report.parity.max_abs_error < 1e-5
    assert [parity.max_abs_error for parity in report.extra_parity] and report.extra_parity[0].max_abs_error < 1e-5
    assert report.extra_parity[0].samples == request.parity.samples
    model = onnx.load_model_from_string(artifact.model_bytes)
    onnx.checker.check_model(model)
    properties = {item.key: item.value for item in model.metadata_props}
    assert properties["obs_dim"] == "5" and properties["action_dim"] == "3" and properties["hidden_dim"] == "5"
    session = ort.InferenceSession(artifact.model_bytes, providers=["CPUExecutionProvider"])
    generator = np.random.default_rng(31)
    for batch_size in (1, 4, 11):
        hidden = np.zeros((batch_size, 5), dtype=np.float32)
        for _ in range(3):
            observations = generator.normal(size=(batch_size, 5)).astype(np.float32)
            with torch.inference_mode():
                mean, next_hidden = actor.mean_step(torch.from_numpy(observations), torch.from_numpy(hidden))
            actions, exported_hidden = session.run(["actions", "next_hidden"], {"obs": observations, "hidden": hidden})
            assert actions.shape == (batch_size, 3) and exported_hidden.shape == (batch_size, 5)
            np.testing.assert_allclose(actions, mean.numpy(), atol=1e-5, rtol=1e-5)
            # The exported memory feeds the next step, so its error would compound.
            np.testing.assert_allclose(exported_hidden, next_hidden.numpy(), atol=1e-5, rtol=1e-5)
            # tanh output; float32 may saturate slightly past 1.0.
            assert np.all(np.abs(exported_hidden) <= 1.0 + 1e-5)
            hidden = exported_hidden


def test_export_stateless_report_has_no_extra_tensors(tmp_path: Path) -> None:
    request, _ = _request(tmp_path, AppoCfg(actor=NetworkCfg(hidden_dims=[6])))
    report = AppoOnnxExporter().export(request).report
    assert report.extra_inputs == () and report.extra_outputs == () and report.extra_parity == ()
