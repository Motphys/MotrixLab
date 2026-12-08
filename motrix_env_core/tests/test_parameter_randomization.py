# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reusable reset terms sample nominal-based, compact, physically valid values."""

import pytest
import torch

from motrix_env_core.base import EnvCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.terms import canonicalize_term_args
from motrix_env_core.mdp.randomization import (
    ActuatorForceRangeRandomizationCfg,
    GeomContactImpedanceRandomizationCfg,
    GeomContactResponseRandomizationCfg,
    JointArmatureRandomizationCfg,
    JointDampingRandomizationCfg,
    JointFrictionLossRandomizationCfg,
    LinkInertiaRandomizationCfg,
)
from motrix_env_core.sim.model import SimModel


def _build(config: EventCfg, value: torch.Tensor) -> BuildContext:
    return BuildContext(
        cfg=EnvCfg(),
        actions={},
        commands={},
        num_envs=5,
        seed=7,
        model=SimModel(
            actuators=(), init_dof_pos=torch.empty(0), others={key: value for key in config.model_queries()}
        ),
    )


def _runtime() -> ManagerContext:
    return ManagerContext(
        env_id=torch.arange(5),
        actions={},
        commands={},
        metrics={},
        sim={},
        dt=0.02,
        sim_reset_requested=torch.zeros(5, dtype=torch.bool),
        terminated=torch.zeros(5, dtype=torch.bool),
        reward=torch.zeros(5),
        rand=RandomSource(),
    )


@pytest.mark.parametrize(
    "cfg_type", [JointArmatureRandomizationCfg, JointDampingRandomizationCfg, JointFrictionLossRandomizationCfg]
)
def test_joint_sampling_uses_nominal_without_cumulative_drift(cfg_type) -> None:
    nominal = torch.tensor([0.1, 0.4])
    config = cfg_type(joints=("a", "b"), scale_range=(0.5, 1.5))
    term = config(_build(config, nominal))
    canonicalize_term_args(term.args, context="test randomization")
    out = torch.empty(2, 2)
    ctx = _runtime()
    ids = torch.tensor([4, 1])
    for _ in range(3):
        term.dispatch(ctx, ids, {"value": out}, *term.args)
        assert torch.all(out >= nominal * 0.5)
        assert torch.all(out <= nominal * 1.5)
    torch.testing.assert_close(nominal, torch.tensor([0.1, 0.4]))


def test_force_range_scaling_preserves_asymmetric_ratio_and_order() -> None:
    nominal = torch.tensor([[-10.0, 5.0], [-4.0, 12.0]])
    config = ActuatorForceRangeRandomizationCfg(actuators=("a", "b"), scale_range=(0.3, 1.2))
    term = config(_build(config, nominal))
    out = torch.empty(2, 2, 2)
    term.dispatch(_runtime(), torch.tensor([4, 1]), {"value": out}, *term.args)
    scale = out / nominal
    torch.testing.assert_close(scale[..., 0], scale[..., 1])
    assert torch.all(out[..., 0] <= out[..., 1])
    assert torch.all((scale >= 0.3) & (scale <= 1.2))


def test_contact_response_rejects_direct_form_sentinel() -> None:
    config = GeomContactResponseRandomizationCfg(geoms=("floor",))
    with pytest.raises(ValueError, match="positive"):
        config(_build(config, torch.tensor([[0.01, -1.0]])))


def test_impedance_sampling_preserves_all_component_constraints() -> None:
    config = GeomContactImpedanceRandomizationCfg(
        geoms=("floor",),
        d0_range=(0.1, 0.5),
        dmax_range=(0.6, 0.99),
        width_range=(0.001, 0.01),
        middle_range=(0.1, 0.9),
        power_range=(1, 3),
    )
    term = config(_build(config, torch.empty(0)))
    out = torch.empty(2, 1, 5)
    term.dispatch(_runtime(), torch.tensor([4, 1]), {"value": out}, *term.args)
    assert torch.all(out[..., 0] <= out[..., 1])
    assert torch.all((out[..., 1] > 0) & (out[..., 1] <= 1))
    assert torch.all(out[..., 2] > 0)
    assert torch.all((out[..., 3] > 0) & (out[..., 3] < 1))
    assert torch.all(out[..., 4] >= 1)


def test_impedance_rejects_potentially_inverted_profile() -> None:
    config = GeomContactImpedanceRandomizationCfg(geoms=("floor",), d0_range=(0.2, 0.9), dmax_range=(0.8, 0.95))
    with pytest.raises(ValueError, match="d0 <= dmax"):
        config(_build(config, torch.empty(0)))


def test_inertia_term_zero_perturbation_preserves_nominal() -> None:
    nominal = torch.tensor([[0.02, 0.025, 0.03, 0.001, -0.002, 0.003]])
    config = LinkInertiaRandomizationCfg(links=("torso",))
    term = config(_build(config, nominal))
    canonicalize_term_args(term.args, context="test inertia")
    out = torch.empty(2, 1, 6)
    term.dispatch(_runtime(), torch.tensor([4, 1]), {"value": out}, *term.args)
    torch.testing.assert_close(out, nominal.expand_as(out))


@pytest.mark.parametrize("bounds", [(-1, 1), (2, 1), (0, float("inf"))])
def test_invalid_sampling_range_fails_at_construction(bounds) -> None:
    config = JointDampingRandomizationCfg(joints=("a",), scale_range=bounds)
    with pytest.raises(ValueError, match="range"):
        config(_build(config, torch.tensor([0.1])))


@pytest.mark.parametrize(
    "cfg_type", [JointArmatureRandomizationCfg, JointDampingRandomizationCfg, JointFrictionLossRandomizationCfg]
)
def test_absolute_joint_range_can_randomize_zero_nominal(cfg_type) -> None:
    config = cfg_type(joints=("a", "b"), value_range=(0.1, 0.2))
    term = config(_build(config, torch.zeros(2)))
    out = torch.empty(2, 2)
    term.dispatch(_runtime(), torch.tensor([4, 1]), {"value": out}, *term.args)
    assert torch.all((out >= 0.1) & (out <= 0.2))


def test_unrepresentable_joint_range_is_rejected() -> None:
    absolute = JointDampingRandomizationCfg(joints=("a",), value_range=(1e40, 1e40))
    with pytest.raises(ValueError, match="range"):
        absolute(_build(absolute, torch.zeros(1)))
    scaled = JointDampingRandomizationCfg(joints=("a",), scale_range=(1e20, 1e20))
    with pytest.raises(ValueError, match="float32"):
        scaled(_build(scaled, torch.tensor([1e20])))


def test_unrepresentable_response_spring_is_rejected() -> None:
    config = GeomContactResponseRandomizationCfg(geoms=("floor",), scale_range=(1e-20, 1e-20))
    with pytest.raises(ValueError, match="spring coefficients"):
        config(_build(config, torch.tensor([[0.02, 1.0]])))


def test_randomization_dispatch_traces_as_full_graph() -> None:
    config = ActuatorForceRangeRandomizationCfg(actuators=("a",), scale_range=(0.5, 1.0))
    term = config(_build(config, torch.tensor([[-3.0, 4.0]])))
    compiled = torch.compile(term.dispatch, backend="eager", fullgraph=True)
    out = torch.empty(2, 1, 2)
    compiled(_runtime(), torch.tensor([4, 1]), {"value": out}, *term.args)
    assert torch.isfinite(out).all()
