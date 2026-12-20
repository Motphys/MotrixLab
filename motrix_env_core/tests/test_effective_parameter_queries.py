# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Effective read declarations are distinct from nominal model queries."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest

from motrix_env_core.sim import model, read
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector


@pytest.mark.parametrize(
    "selector,parameter,query_type,hook",
    [
        (ActuatorSelector, "kp", read.ActuatorKpQuery, "compile_actuator_kp"),
        (ActuatorSelector, "damping", read.ActuatorDampingQuery, "compile_actuator_damping"),
        (ActuatorSelector, "force_range", read.ActuatorForceRangeQuery, "compile_actuator_force_range"),
        (JointSelector, "armature", read.JointArmatureQuery, "compile_joint_armature"),
        (JointSelector, "damping", read.JointDampingQuery, "compile_joint_damping"),
        (JointSelector, "friction_loss", read.JointFrictionLossQuery, "compile_joint_friction_loss"),
        (LinkSelector, "mass", read.LinkMassQuery, "compile_link_mass"),
        (LinkSelector, "center_of_mass", read.LinkCenterOfMassQuery, "compile_link_center_of_mass"),
        (LinkSelector, "inertia", read.LinkInertiaQuery, "compile_link_inertia"),
        (GeomSelector, "friction", read.GeomFrictionQuery, "compile_geom_friction"),
        (GeomSelector, "size", read.GeomSizeQuery, "compile_geom_size"),
        (GeomSelector, "contact_response", read.GeomContactResponseQuery, "compile_geom_contact_response"),
        (GeomSelector, "contact_impedance", read.GeomContactImpedanceQuery, "compile_geom_contact_impedance"),
    ],
)
def test_effective_query_dispatch_preserves_order_and_is_immutable(
    selector: type[ActuatorSelector | JointSelector | LinkSelector | GeomSelector],
    parameter: str,
    query_type: type[read.OverrideParameterQuery],
    hook: str,
) -> None:
    targets = ("second", "first")
    selection = selector(entity=None, names=targets)
    query = getattr(selection, parameter)
    nominal = getattr(selection, f"default_{parameter}")
    assert isinstance(nominal, model.ModelQuery)
    assert nominal.selection is selection
    assert isinstance(query, read.OverrideParameterQuery)
    assert isinstance(query, query_type)
    assert query.selection is selection
    compiler = Mock(spec=read.SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap(actuator_names=targets)
    query.compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(targets)
    with pytest.raises(FrozenInstanceError):
        query.selection = selector(entity=None, names=("other",))
    with pytest.raises(NotImplementedError, match=query_type.__name__):
        getattr(read.SimDataQueryCompiler, hook)(compiler, targets)
