# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Effective read declarations are distinct from nominal model queries."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import ActuatorKpQuery as NominalKpQuery
from motrix_env_core.sim.read import (
    ActuatorDampingQuery,
    ActuatorKpQuery,
    GeomFrictionQuery,
    LinkCenterOfMassQuery,
    LinkMassQuery,
    OverrideParameterQuery,
    SimDataQuery,
    SimDataQueryCompiler,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector


@pytest.mark.parametrize(
    "kind,selector,hook",
    [
        (ActuatorKpQuery, ActuatorSelector, "compile_actuator_kp"),
        (ActuatorDampingQuery, ActuatorSelector, "compile_actuator_damping"),
        (GeomFrictionQuery, GeomSelector, "compile_geom_friction"),
        (LinkMassQuery, LinkSelector, "compile_link_mass"),
        (LinkCenterOfMassQuery, LinkSelector, "compile_link_center_of_mass"),
    ],
)
def test_effective_query_dispatch_preserves_order_and_is_immutable(kind, selector, hook) -> None:
    targets = ("second", "first")
    selection = selector(entity=None, names=targets)
    query = kind(selection=selection)
    assert isinstance(query, OverrideParameterQuery)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap(actuator_names=targets)
    query.compile_with(compiler, key="physical")
    getattr(compiler, hook).assert_called_once_with("physical", targets)
    assert query == kind(selection=selection)
    with pytest.raises(FrozenInstanceError):
        query.selection = selector(entity=None, names=("other",))
    with pytest.raises(NotImplementedError, match=kind.__name__):
        getattr(SimDataQueryCompiler, hook)(compiler, "physical", targets)


def test_nominal_and_effective_gain_queries_have_separate_contracts() -> None:
    assert not isinstance(NominalKpQuery(ActuatorSelector(names=("a",))), SimDataQuery)
    assert isinstance(ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=("a",))), SimDataQuery)
