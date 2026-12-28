# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Link mass targets compile local selectors and retain exact target order."""

from unittest.mock import Mock

import pytest

from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import LinkMassWrite, SimWriteCompiler


def test_link_mass_selection_compiles_immutably_and_dispatches_exact_order() -> None:
    model = SimModel(
        entity_map=SceneEntityMap(entities={"robot": EntityNames(links={"root": "robot/root", "foot": "robot/foot"})}),
        query_values={},
    )
    selection = LinkSelector(names=("foot", "root"))
    write = LinkMassWrite(selection=selection)
    original_hash = hash(write)
    lookup = {write: "original"}
    for entity_map, expected in (
        (model.entity_map, ("robot/foot", "robot/root")),
        (
            SceneEntityMap(entities={"robot": EntityNames(links={"root": "other/root", "foot": "other/foot"})}),
            ("other/foot", "other/root"),
        ),
    ):
        compiler = Mock(spec=SimWriteCompiler)
        compiler.entity_map = entity_map
        write.compile_with(compiler, "mass")
        compiler.compile_link_mass.assert_called_once_with("mass", expected)
        assert hash(write) == original_hash
        assert lookup[write] == "original"


@pytest.mark.parametrize("exact", [("engine/second", "engine/first")])
def test_link_mass_exact_targets_remain_concrete(exact: tuple[str, ...]) -> None:
    write = LinkMassWrite(selection=LinkSelector(entity=None, names=exact))
    compiler = Mock(spec=SimWriteCompiler)
    write.compile_with(compiler, "mass")
    compiler.compile_link_mass.assert_called_once_with("mass", exact)


def test_link_mass_requires_valid_exact_or_selected_targets() -> None:
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = SceneEntityMap()
    with pytest.raises(ValueError, match="mass.*unknown entity"):
        LinkMassWrite(selection=LinkSelector()).compile_with(compiler, "mass")
    compiler.compile_link_mass.assert_not_called()
