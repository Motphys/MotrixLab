# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Effective read declarations are distinct from nominal model queries."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest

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


@pytest.mark.parametrize(
    "kind,field,hook",
    [
        (ActuatorKpQuery, "actuators", "compile_actuator_kp"),
        (ActuatorDampingQuery, "actuators", "compile_actuator_damping"),
        (GeomFrictionQuery, "geoms", "compile_geom_friction"),
        (LinkMassQuery, "links", "compile_link_mass"),
        (LinkCenterOfMassQuery, "links", "compile_link_center_of_mass"),
    ],
)
def test_effective_query_dispatch_preserves_order_and_is_immutable(kind, field, hook) -> None:
    targets = ("second", "first")
    query = kind(**{field: targets})
    assert isinstance(query, OverrideParameterQuery)
    compiler = Mock(spec=SimDataQueryCompiler)
    query.compile_with(compiler, key="physical")
    getattr(compiler, hook).assert_called_once_with("physical", targets)
    assert query == kind(**{field: targets})
    with pytest.raises(FrozenInstanceError):
        setattr(query, field, ("other",))
    with pytest.raises(NotImplementedError, match=kind.__name__):
        getattr(SimDataQueryCompiler, hook)(compiler, "physical", targets)


def test_nominal_and_effective_gain_queries_have_separate_contracts() -> None:
    assert not isinstance(NominalKpQuery(names=("a",)), SimDataQuery)
    assert isinstance(ActuatorKpQuery(actuators=("a",)), SimDataQuery)
