# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Reusable reset terms sample nominal-based, compact, physically valid values."""

import pytest
import torch

from motrix_env_core.base import EnvCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.resolver import ManagerTermResolver, TermCall
from motrix_env_core.manager.runtime import _collect_model_queries
from motrix_env_core.math.rotation import quat_to_mat
from motrix_env_core.mdp.randomization import (
    randomize_contact_impedance,
    randomize_link_inertia,
    randomize_parameter,
    randomize_parameter_offset,
)
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import LinkCenterOfMassQuery, LinkMassQuery, ModelQuery, SimModel, SimModelDeclaration
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector


def _prepare(config: FuncEventCfg, value: torch.Tensor) -> TermCall:
    inputs = [value for value in config.params.values() if isinstance(value, SimModelDeclaration)]
    model = SimModel(
        entity_map=SceneEntityMap(
            entities={
                "robot": EntityNames(
                    joints={"a": "a", "b": "b"}, links={"a": "a", "torso": "torso"}, actuators={"a": "a", "b": "b"}
                )
            }
        ),
        query_values={declaration: value for declaration in inputs if isinstance(declaration, ModelQuery)},
    )
    build = BuildContext(cfg=EnvCfg(), actions={}, commands={}, num_envs=5, seed=7, model=model)
    term = config(build)
    sim_model_params = {declaration: declaration.resolve(model, context="test randomization") for declaration in inputs}
    resolver = ManagerTermResolver(sim_model_params=sim_model_params)
    return TermCall(
        function=term.dispatch,
        args=(),
        kwargs={key: resolver._resolve_term_arg(value, path=f"params[{key!r}]") for key, value in term.kwargs.items()},
    )


def _inertia_config(name: str) -> FuncEventCfg:
    links = LinkSelector(names=(name,))
    return FuncEventCfg(
        mode="sim_reset",
        func=randomize_link_inertia,
        params={
            "moments": links.write.principal_moments,
            "axes": links.write.principal_axes,
            "nominal": links.default_inertia,
            "log_range": (0.0, 0.0),
            "shear_range": (0.0, 0.0),
        },
    )


def _runtime() -> ManagerContext:
    return RLManagerContext(
        env_id=torch.arange(5),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(5, dtype=torch.bool),
        terminated=torch.zeros(5, dtype=torch.bool),
        truncated=torch.zeros(5, dtype=torch.bool),
        sim_failed=torch.zeros(5, dtype=torch.bool),
        episode_steps=torch.zeros(5, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        reward=torch.zeros(5),
        rand=RandomSource(),
    )


@pytest.mark.parametrize(
    "parameter",
    ["armature", "damping", "friction_loss"],
)
def test_joint_sampling_uses_nominal_without_cumulative_drift(parameter: str) -> None:
    nominal = torch.tensor([0.1, 0.4])
    selection = JointSelector(names=("a", "b"))
    config = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={
            "output": getattr(selection.write, parameter),
            "nominal": getattr(selection, f"default_{parameter}"),
            "ranges": (0.5, 1.5),
        },
    )
    term = _prepare(config, nominal)
    out = torch.empty(2, 2)
    ctx = _runtime()
    ids = torch.tensor([4, 1])
    for _ in range(3):
        term.invoke(ctx, ids, sim_writes={"params['output']": out})
        assert torch.all(out >= nominal * 0.5)
        assert torch.all(out <= nominal * 1.5)
    torch.testing.assert_close(nominal, torch.tensor([0.1, 0.4]))


@pytest.mark.parametrize("parameter", ["mass", "center_of_mass"])
def test_single_link_collection_retains_target_axis_and_shared_scale(parameter: str) -> None:
    selection = LinkSelector(names=("torso",))
    nominal = torch.tensor([2.0]) if parameter == "mass" else torch.tensor([[1.0, -2.0, 3.0]])
    write = selection.write.mass if parameter == "mass" else selection.write.center_of_mass
    query = LinkMassQuery(selection=selection) if parameter == "mass" else LinkCenterOfMassQuery(selection=selection)
    config = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={"output": write, "nominal": query, "ranges": (0.5, 1.5)},
    )
    original = nominal.clone()
    term = _prepare(config, nominal)
    output = torch.empty((2, *nominal.shape))
    term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes={"params['output']": output})

    assert output.shape[1] == 1
    ratios = (output / nominal).reshape(2, 1, -1)
    torch.testing.assert_close(ratios, ratios[..., :1].expand_as(ratios))
    assert torch.all((ratios >= 0.5) & (ratios <= 1.5))
    torch.testing.assert_close(nominal, original)


@pytest.mark.parametrize(
    ("names", "nominal", "amplitude"),
    [
        (("torso",), torch.tensor([[1.0, -2.0, 3.0]]), torch.tensor([0.1, 0.0, 0.3])),
        (("a", "torso"), torch.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]]), torch.tensor(0.2)),
        (("a", "torso"), torch.ones(2, 3), torch.tensor([[0.1], [0.4]])),
    ],
)
def test_parameter_offset_broadcasts_bounds_and_restarts_from_readonly_nominal(
    names: tuple[str, ...], nominal: torch.Tensor, amplitude: torch.Tensor
) -> None:
    selection = LinkSelector(names=names)
    config = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter_offset,
        params={
            "nominal": LinkCenterOfMassQuery(selection=selection),
            "amplitude": amplitude,
            "output": selection.write.center_of_mass,
        },
    )
    term = _prepare(config, nominal)
    output = torch.empty(2, *nominal.shape)
    before = nominal.clone()
    amplitude_before = amplitude.clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        for _ in range(3):
            output.fill_(123.0)
            term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes={"params['output']": output})
            assert torch.all(output >= nominal - amplitude)
            assert torch.all(output <= nominal + amplitude)
            torch.testing.assert_close(nominal, before)
            torch.testing.assert_close(amplitude, amplitude_before)


def test_parameter_offset_samples_components_targets_and_rows_independently() -> None:
    nominal = torch.zeros(2, 3)
    amplitude = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    output = torch.empty(2, 2, 3)
    compiled = torch.compile(randomize_parameter_offset, backend="eager", fullgraph=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        compiled(_runtime(), torch.tensor([4, 1]), nominal=nominal, amplitude=amplitude, output=output)
    normalized = output / amplitude
    assert torch.unique(normalized).numel() == output.numel()
    assert torch.all((normalized >= -1.0) & (normalized <= 1.0))


def test_force_range_scaling_preserves_asymmetric_ratio_and_order() -> None:
    nominal = torch.tensor([[-10.0, 5.0], [-4.0, 12.0]])
    selection = ActuatorSelector(names=("a", "b"))
    config = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={"output": selection.write.force_range, "nominal": selection.default_force_range, "ranges": (0.3, 1.2)},
    )
    term = _prepare(config, nominal)
    out = torch.empty(2, 2, 2)
    term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes={"params['output']": out})
    scale = out / nominal
    torch.testing.assert_close(scale[..., 0], scale[..., 1])
    assert torch.all(out[..., 0] <= out[..., 1])
    assert torch.all((scale >= 0.3) & (scale <= 1.2))


def test_impedance_sampling_preserves_all_component_constraints() -> None:
    config = FuncEventCfg(
        mode="sim_reset",
        func=randomize_contact_impedance,
        params={
            "output": GeomSelector(names=("floor",)).write.contact_impedance,
            "lower": torch.tensor([0.1, 0.6, 0.001, 0.1, 1.0]),
            "upper": torch.tensor([0.5, 0.99, 0.01, 0.9, 3.0]),
        },
    )
    term = _prepare(config, torch.empty(0))
    out = torch.empty(2, 1, 5)
    term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes={"params['output']": out})
    assert torch.all(out[..., 0] <= out[..., 1])
    assert torch.all((out[..., 1] > 0) & (out[..., 1] <= 1))
    assert torch.all(out[..., 2] > 0)
    assert torch.all((out[..., 3] > 0) & (out[..., 3] < 1))
    assert torch.all(out[..., 4] >= 1)


def _inertia_outputs() -> dict[str, torch.Tensor]:
    return {"params['moments']": torch.empty(2, 1, 3), "params['axes']": torch.empty(2, 1, 4)}


def _assert_inertia(outputs: dict[str, torch.Tensor], nominal: torch.Tensor) -> None:
    rotation = quat_to_mat(outputs["params['axes']"])
    matrix = rotation @ torch.diag_embed(outputs["params['moments']"]) @ rotation.mT
    packed = matrix[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    torch.testing.assert_close(packed, nominal.expand_as(packed))


def test_inertia_term_zero_perturbation_preserves_nominal() -> None:
    nominal = torch.tensor([[0.02, 0.025, 0.03, 0.001, -0.002, 0.003]])
    config = _inertia_config("torso")
    term = _prepare(config, nominal)
    outputs = _inertia_outputs()
    term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes=outputs)
    _assert_inertia(outputs, nominal)


@pytest.mark.parametrize(
    "parameter",
    ["armature", "damping", "friction_loss"],
)
def test_absolute_joint_range_can_randomize_zero_nominal(parameter: str) -> None:
    selection = JointSelector(names=("a", "b"))
    config = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={
            "output": getattr(selection.write, parameter),
            "nominal": torch.empty(0),
            "operation": "abs",
            "ranges": (0.1, 0.2),
        },
    )
    term = _prepare(config, torch.empty(0))
    out = torch.empty(2, 2)
    term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes={"params['output']": out})
    assert torch.all((out >= 0.1) & (out <= 0.2))


def test_invalid_physical_inertia_is_rejected_by_dispatch() -> None:
    term = _prepare(_inertia_config("a"), torch.tensor([[1.0, 1.0, 3.0, 0.0, 0.0, 0.0]]))
    with pytest.raises(RuntimeError):
        term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes=_inertia_outputs())


def test_inertia_dispatch_uses_current_readonly_nominal() -> None:
    nominal = torch.tensor([[5.0, 4.0, 3.0, 0.0, 0.0, 0.0]])
    term = _prepare(_inertia_config("a"), nominal)
    outputs = _inertia_outputs()
    for scale in (1.0, 2.0, 3.0):
        nominal.copy_(torch.tensor([[5.0, 4.0, 3.0, 0.0, 0.0, 0.0]]) * scale)
        before = nominal.clone()
        term.invoke(_runtime(), torch.tensor([4, 1]), sim_writes=outputs)
        _assert_inertia(outputs, before)
        torch.testing.assert_close(nominal, before)


def test_randomization_dispatch_traces_as_full_graph() -> None:
    selection = ActuatorSelector(names=("a",))
    config = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={"output": selection.write.force_range, "nominal": selection.default_force_range, "ranges": (0.5, 1.0)},
    )
    term = _prepare(config, torch.tensor([[-3.0, 4.0]]))
    compiled = torch.compile(term.invoke, backend="eager", fullgraph=True)
    out = torch.empty(2, 1, 2)
    compiled(_runtime(), torch.tensor([4, 1]), sim_writes={"params['output']": out})
    assert torch.isfinite(out).all()


def test_inertia_event_declares_nominal_query_before_compilation() -> None:
    config = _inertia_config("torso")
    env_cfg = ManagerBasedRLEnvCfg(events={"inertia": config})
    query = config.params["nominal"]
    assert _collect_model_queries(env_cfg, {}) == (query,)


@pytest.mark.parametrize("backend", ["eager", pytest.param("inductor", marks=pytest.mark.slow)])
def test_inertia_event_compiles_fullgraph_and_rejects_invalid_values(backend: str) -> None:
    nominal = torch.tensor([[5.0, 4.0, 3.0, 0.0, 0.0, 0.0]])
    original = nominal.clone()
    term = _prepare(_inertia_config("a"), nominal)
    compiled = torch.compile(term.invoke, backend=backend, fullgraph=True)
    outputs = _inertia_outputs()
    for _ in range(2):
        compiled(_runtime(), torch.tensor([4, 1]), sim_writes=outputs)
        _assert_inertia(outputs, original)
        torch.testing.assert_close(nominal, original)
    nominal.copy_(torch.tensor([[1.0, 1.0, 3.0, 0.0, 0.0, 0.0]]))
    for output in outputs.values():
        output.fill_(-123.0)
    with pytest.raises(RuntimeError, match="positive-definite"):
        compiled(_runtime(), torch.tensor([4, 1]), sim_writes=outputs)
    for output in outputs.values():
        torch.testing.assert_close(output, torch.full_like(output, -123.0))
