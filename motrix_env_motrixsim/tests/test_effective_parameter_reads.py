# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Effective parameter reads follow real overrides, not nominal model metadata."""

from pathlib import Path

import motrixsim as mtx
import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.read import (
    ActuatorDampingQuery,
    ActuatorKpQuery,
    GeomFrictionQuery,
    JointPositionQuery,
    LinkCenterOfMassQuery,
    LinkMassQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    CtrlTargetsWrite,
    GeomFrictionWrite,
    JointPositionWrite,
    LinkComWrite,
    LinkMassWrite,
)
from motrix_env_motrixsim.runtime import MotrixSimBackend
from motrix_env_motrixsim.sim_data import compile_read_program

pytestmark = pytest.mark.integration


@pytest.fixture
def backend(tmp_path: Path) -> MotrixSimBackend:
    path = tmp_path / "parameters.xml"
    path.write_text("""<mujoco><worldbody>
      <body name="first"><joint name="j1" type="hinge"/>
        <geom name="g1" type="sphere" size="0.1" mass="1" friction="0.6 0.02 0.003"/>
        <body name="second" pos="0 0 0.3"><joint name="j2" type="hinge"/>
          <geom name="g2" type="sphere" size="0.1" mass="2" friction="0.8 0.03 0.004"/>
        </body>
      </body></worldbody><actuator>
      <position name="a1" joint="j1" kp="10" kv="1"/>
      <position name="a2" joint="j2" kp="20" kv="2"/>
      </actuator></mujoco>""")
    return MotrixSimBackend(SceneCfg(file=path), SimCfg(gravity=(0, 0, 0)), 3)


def queries():
    return {
        "kp": ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=("a2", "a1"))),
        "damping": ActuatorDampingQuery(selection=ActuatorSelector(entity=None, names=("a2", "a1"))),
        "friction": GeomFrictionQuery(selection=GeomSelector(entity=None, names=("g2", "g1"))),
        "mass": LinkMassQuery(selection=LinkSelector(entity=None, names=("second", "first"))),
        "com": LinkCenterOfMassQuery(selection=LinkSelector(entity=None, names=("second", "first"))),
    }


def test_effective_reads_order_overrides_aliases_and_partial_isolation(backend: MotrixSimBackend) -> None:
    declared = queries()
    reads = backend.compile_reads(
        {
            **declared,
            "alias": declared["kp"],
            "q": JointPositionQuery(selection=JointSelector(entity=None, names=("j1", "j2"))),
        }
    )
    reads.execute()
    assert reads["kp"] is reads["alias"]
    torch.testing.assert_close(reads["kp"], torch.tensor([[20.0, 10.0]]).expand(3, -1))
    torch.testing.assert_close(reads["damping"], torch.tensor([[2.0, 1.0]]).expand(3, -1))
    torch.testing.assert_close(reads["mass"], torch.tensor([[2.0, 1.0]]).expand(3, -1))
    torch.testing.assert_close(
        reads["friction"], torch.tensor([[[0.8, 0.03, 0.004], [0.6, 0.02, 0.003]]]).expand(3, -1, -1)
    )
    views = {key: reads[key] for key in declared}
    before = {key: value.clone() for key, value in views.items()}
    writes = backend.compile_writes(
        {
            "kp": ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("a2", "a1"))),
            "damping": ActuatorDampingWrite(selection=ActuatorSelector(entity=None, names=("a2", "a1"))),
            "friction": GeomFrictionWrite(selection=GeomSelector(entity=None, names=("g2", "g1"))),
            "mass": LinkMassWrite(selection=LinkSelector(entity=None, names=("second", "first"))),
            "com": LinkComWrite(selection=LinkSelector(entity=None, names=("second", "first"))),
        }
    )
    expected = {}
    for key, view in views.items():
        expected[key] = torch.arange(view.numel(), dtype=torch.float32).reshape(view.shape) * 0.01 + 0.1
        writes.buffer(key).copy_(expected[key])
    # Change all underlying worlds, but refresh a non-monotonic subset only.
    writes.execute()
    reads.execute(torch.tensor([2, 0]))
    for key, view in views.items():
        assert reads[key] is view
        torch.testing.assert_close(view[[2, 0]], expected[key][[2, 0]])
        torch.testing.assert_close(view[1], before[key][1])
    reads.execute(torch.empty(0, dtype=torch.int64))
    for key, view in views.items():
        torch.testing.assert_close(view[1], before[key][1])
    reads.execute()
    for key, view in views.items():
        torch.testing.assert_close(view, expected[key])
    # Native setters bypass compiled writes and require explicit invalidation.
    backend._model.get_actuator("a2").set_kp_override(backend._data, [31.0, 32.0, 33.0])
    backend.invalidate_effective_parameters()
    reads.execute(torch.tensor([1]))
    torch.testing.assert_close(reads["kp"][:, 0], torch.tensor([0.1, 32.0, 0.14]))
    host_only = backend.compile_reads(declared)
    host_only.execute()
    reads.execute()
    torch.testing.assert_close(host_only["kp"], reads["kp"])
    assert host_only.arena_bytes == sum(value.numel() * value.element_size() for value in views.values())
    assert reads.keys == (*declared, "alias", "q")
    for key, query in declared.items():
        assert reads.query(key) == query
    # A clean parameter cache must not suppress live state in the same program.
    positions = backend.compile_writes({"q": JointPositionWrite(selection=JointSelector(entity=None, names=("j1",)))})
    positions.buffer("q").fill_(0.25)
    positions.execute()
    reads.execute(torch.tensor([2, 0]))
    torch.testing.assert_close(reads["q"][:, 0], torch.tensor([0.25, 0.0, 0.25]))


@pytest.mark.parametrize(
    "kind,field",
    [
        (ActuatorKpQuery, "actuators"),
        (ActuatorDampingQuery, "actuators"),
        (GeomFrictionQuery, "geoms"),
        (LinkMassQuery, "links"),
        (LinkCenterOfMassQuery, "links"),
    ],
)
@pytest.mark.parametrize("targets", [(), ("missing",), ("missing", "missing")])
def test_effective_queries_reject_invalid_targets(backend, kind, field, targets) -> None:
    with pytest.raises((ValueError, KeyError)):
        selection = {"actuators": ActuatorSelector, "geoms": GeomSelector, "links": LinkSelector}[field](
            entity=None, names=targets
        )
        backend.compile_reads({"parameter": kind(selection=selection)})


def test_cache_refreshes_only_dirty_selected_worlds_and_programs(backend, monkeypatch) -> None:
    # Getter calls are the costly native boundary this cache promises to skip.
    original = mtx.PositionActuator.get_kp_override
    batches = []

    def counted(actuator, data):
        batches.append(data.shape[0])
        return original(actuator, data)

    monkeypatch.setattr(mtx.PositionActuator, "get_kp_override", counted)
    first = backend.compile_reads({"kp": ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=("a1",)))})
    second = backend.compile_reads({"kp": ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=("a1",)))})
    first.execute(torch.tensor([2, 0]))
    assert batches == [2]
    first.execute(torch.tensor([0, 2]))
    assert batches == [2]
    first.execute()
    assert batches == [2, 1]
    second.execute()
    assert batches == [2, 1, 3]
    second_before = second["kp"].clone()

    actions = backend.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))})
    actions.execute()
    poses = backend.compile_writes({"q": JointPositionWrite(selection=JointSelector(entity=None, names=("j1",)))})
    poses.execute()
    backend.step(1)
    first.execute()
    second.execute()
    assert batches == [2, 1, 3]

    writes = backend.compile_writes({"kp": ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("a1",)))})
    writes.buffer("kp").fill_(37)
    writes.execute(torch.tensor([2, 0]))
    first.execute(torch.tensor([2]))
    assert batches == [2, 1, 3, 1]
    torch.testing.assert_close(first["kp"].flatten(), torch.tensor([10.0, 10.0, 37.0]))
    torch.testing.assert_close(second["kp"], second_before)
    first.execute()
    assert batches == [2, 1, 3, 1, 1]
    second.execute()
    assert batches == [2, 1, 3, 1, 1, 2]
    torch.testing.assert_close(first["kp"], second["kp"])
    second.execute(torch.empty(0, dtype=torch.int64))
    assert batches == [2, 1, 3, 1, 1, 2]


@pytest.mark.parametrize(
    "reset_fields",
    [
        {},
        {"q": JointPositionWrite(selection=JointSelector(entity=None, names=("j1",)))},
        {"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))},
    ],
)
def test_reset_refreshes_effective_parameters_for_selected_rows(backend, reset_fields) -> None:
    reads = backend.compile_reads(queries())
    reads.execute()
    defaults = {key: reads[key].clone() for key in reads.keys}
    writes = backend.compile_writes(
        {
            "kp": ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("a2", "a1"))),
            "damping": ActuatorDampingWrite(selection=ActuatorSelector(entity=None, names=("a2", "a1"))),
            "friction": GeomFrictionWrite(selection=GeomSelector(entity=None, names=("g2", "g1"))),
            "mass": LinkMassWrite(selection=LinkSelector(entity=None, names=("second", "first"))),
            "com": LinkComWrite(selection=LinkSelector(entity=None, names=("second", "first"))),
        }
    )
    for key in reads.keys:
        writes.buffer(key).fill_(0.125)
    writes.execute()
    reads.execute()
    changed = {key: reads[key].clone() for key in reads.keys}
    reset = backend.compile_writes(reset_fields, reset=True)
    reset.execute(torch.tensor([2, 0]))
    reads.execute()
    # Native 1.0.0 restores link/material overrides but retains actuator gains.
    # Cache correctness follows actual native readback rather than inventing a
    # model-default result for overrides the engine retains.
    live = compile_read_program(backend._model, backend._data, queries(), entity_map=backend.entity_map)
    live.execute()
    for key in reads.keys:
        torch.testing.assert_close(reads[key], live[key])
        if key in ("friction", "mass", "com"):
            torch.testing.assert_close(reads[key][[0, 2]], defaults[key][[0, 2]])
        torch.testing.assert_close(reads[key][1], changed[key][1])


def test_state_only_reset_preserves_native_parameter_overrides(backend: MotrixSimBackend) -> None:
    link = LinkSelector(entity=None, names=("first",))
    joint = JointSelector(entity=None, names=("j1",))
    writes = backend.compile_writes({"mass": LinkMassWrite(selection=link), "q": JointPositionWrite(selection=joint)})
    writes.buffer("mass")[:, 0] = torch.tensor([3.0, 4.0, 5.0])
    writes.buffer("q").fill_(0.5)
    writes.execute()

    backend.compile_writes({}, reset=True, reset_overrides=False).execute(torch.tensor([2, 0]))
    live = compile_read_program(
        backend._model,
        backend._data,
        {"mass": LinkMassQuery(selection=link), "q": JointPositionQuery(selection=joint)},
        entity_map=backend.entity_map,
    )
    live.execute()
    torch.testing.assert_close(live["mass"].flatten(), torch.tensor([3.0, 4.0, 5.0]))
    torch.testing.assert_close(live["q"].flatten(), torch.tensor([0.0, 0.5, 0.0]))


def test_native_rejections_and_outliers_use_actual_readbacks(backend) -> None:
    reads = backend.compile_reads({"kp": ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=("a1",)))})
    reads.execute()
    writes = backend.compile_writes({"kp": ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("a1",)))})
    writes.buffer("kp")[:, 0] = torch.tensor([1e12, -1.0, float("nan")])
    writes.execute()
    reads.execute()
    torch.testing.assert_close(reads["kp"].flatten(), torch.tensor([1e12, 10.0, 10.0]))
    # Rejected writes must not poison the cache with their requested values.
    writes.buffer("kp").fill_(float("inf"))
    writes.execute()
    reads.execute()
    torch.testing.assert_close(reads["kp"].flatten(), torch.tensor([1e12, 10.0, 10.0]))


def test_standalone_native_reads_are_live_and_backend_requires_invalidation(backend) -> None:
    declared = {"kp": ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=("a1",)))}
    live = compile_read_program(backend._model, backend._data, declared, entity_map=backend.entity_map)
    cached = backend.compile_reads(declared)
    live.execute()
    cached.execute()
    backend._model.get_actuator("a1").set_kp_override(backend._data, [41.0, 42.0, 43.0])
    live.execute()
    cached.execute()
    torch.testing.assert_close(live["kp"].flatten(), torch.tensor([41.0, 42.0, 43.0]))
    torch.testing.assert_close(cached["kp"].flatten(), torch.tensor([10.0, 10.0, 10.0]))
    backend.invalidate_effective_parameters(torch.tensor([2, 0]))
    cached.execute()
    torch.testing.assert_close(cached["kp"].flatten(), torch.tensor([41.0, 10.0, 43.0]))
    backend.invalidate_effective_parameters(torch.tensor([1]))
    cached.execute()
    torch.testing.assert_close(cached["kp"], live["kp"])


def test_distinct_host_declarations_alias_resolved_targets(backend: MotrixSimBackend) -> None:
    local = ActuatorKpQuery(selection=ActuatorSelector(names=("second", "first")))
    exact = ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=("a2", "a1")))
    declarations = {"read:0": local, "parameter": exact}
    reads = compile_read_program(
        backend._model,
        backend._data,
        declarations,
        entity_map=SceneEntityMap(
            entities={"robot": EntityNames(actuators={"first": "a1", "second": "a2"})},
            actuator_names=("a1", "a2"),
        ),
    )
    reads.execute()
    assert local != exact
    assert reads["read:0"] is reads["parameter"]
    assert reads.arena_bytes == 3 * 2 * 4
    torch.testing.assert_close(reads["parameter"], torch.tensor([[20.0, 10.0]]).expand(3, -1))
    for key, declaration in declarations.items():
        assert reads.query(key) is declaration
