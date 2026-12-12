# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace

import motrixsim as mtx
import numpy as np
import pytest
import torch

from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    BodyJointPositionQuery,
    BodyJointVelocityQuery,
    DofPositionQuery,
    DofVelocityQuery,
    GeomLinearVelocityQuery,
    GeomPairCollidingQuery,
    GeomPositionQuery,
    GeomQuaternionQuery,
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
    LinkNetContactForceQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
    SimDataQueryCompiler,
    SitePositionQuery,
    SiteQuaternionQuery,
)
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomCartesianSelector, GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_motrixsim.sim_data import compile_read_program

# Native source kinds the fakes below know how to fill, mapped to their
# per-link width and value offset inside one query-buffer row.
_LINK_SOURCES = {
    mtx.query.LinkPosition: (3, 0.0),
    mtx.query.LinkRotation: (4, 10.0),
    mtx.query.LinkLinearVelocity: (3, 20.0),
    mtx.query.LinkAngularVelocity: (3, 30.0),
    mtx.query.LinkNetContactForces: (6, 30.0),
}

# Fake geom offsets by geom index, mirroring _Model.geoms below.
_GEOM_OFFSETS = {4: 50.0, 5: 60.0}
_SITE_OFFSETS = {"tip": 40.0, "heel": 70.0}


class _Data:
    def __init__(
        self,
        values: list[float],
        *,
        dof_pos=None,
        dof_vel=None,
        actuator_ctrls=None,
    ) -> None:
        self.values = np.asarray(values, dtype=np.float32)
        self.shape = (len(values),)
        self.dof_pos = self.values[:, None] if dof_pos is None else np.asarray(dof_pos, dtype=np.float32)
        self.dof_vel = self.values[:, None] if dof_vel is None else np.asarray(dof_vel, dtype=np.float32)
        self.actuator_ctrls = (
            self.values[:, None] if actuator_ctrls is None else np.asarray(actuator_ctrls, dtype=np.float32)
        )


class _Link:
    def __init__(self, index: int, name: str) -> None:
        self.index = index
        self.name = name


@dataclass(frozen=True)
class _Actuator:
    name: str


class _Body:
    index = 5
    name = "robot"
    num_joint_dof_pos = 2
    num_joint_dof_vel = 2


class _QueryField:
    def __init__(self, name: str, shape: tuple[int, ...], offset: int, size: int) -> None:
        self.name = name
        self.shape = shape
        self.offset = offset
        self.size = size


class _PoseObject:
    """Fake named scene object exposing a batched pose getter (site or geom)."""

    def __init__(self, index: int, name: str, offset: float, calls: list[str], kind: str) -> None:
        self.index = index
        self.name = name
        self._offset = offset
        self._calls = calls
        self._kind = kind

    def get_pose(self, data: _Data) -> np.ndarray:
        self._calls.append(f"{self._kind}:{self.name}")
        pose = np.zeros((data.values.shape[0], 7), dtype=np.float32)
        pose[:, :3] = data.values[:, None] + np.float32(self._offset) + np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
        pose[:, 3:7] = data.values[:, None] + np.float32(self._offset) + np.float32(100.0)
        return pose


class _ContactQuery:
    def __init__(self, data: _Data, calls: list[str]) -> None:
        self._data = data
        self._calls = calls

    def is_colliding(self, pairs: np.ndarray) -> np.ndarray:
        self._calls.append("contact_query")
        rows = self._data.values.shape[0]
        result = np.zeros((rows, pairs.shape[0]), dtype=bool)
        result[:, 0] = self._data.values > 0.5
        return result


# Whole-space native sources: one full-batch array on the fake data each.
_WHOLE_SPACE_SOURCES = {
    mtx.query.DofPosition: lambda data, row: data.dof_pos[row],
    mtx.query.DofVelocity: lambda data, row: data.dof_vel[row],
    mtx.query.ActuatorControls: lambda data, row: data.actuator_ctrls[row],
}

# Native geom sources: per-slot width and value base, mirroring _Model.geoms.
_GEOM_SOURCES = {
    mtx.query.GeomPosition: (3, np.float32([0.0, 1.0, 2.0])),
    mtx.query.GeomRotation: (4, np.float32(100.0)),
    mtx.query.GeomLinearVelocity: (3, np.float32([3.0, 4.0, 5.0])),
}
_SITE_SOURCES = {
    mtx.query.SitePosition: (3, np.float32([0.0, 1.0, 2.0])),
    mtx.query.SiteRotation: (4, np.float32(100.0)),
}


def _source_fill(source: object) -> tuple[int, object]:
    """Per-slot width and value base for one selection-based native source."""
    if type(source) in _LINK_SOURCES:
        return _LINK_SOURCES[type(source)]
    if type(source) in _GEOM_SOURCES:
        return _GEOM_SOURCES[type(source)]
    return _SITE_SOURCES[type(source)]


def _source_identity(source: object) -> tuple:
    if isinstance(source, (mtx.query.BodyDofPosition, mtx.query.BodyDofVelocity)):
        return (type(source), source.body, source.include_base)
    if isinstance(source, mtx.query.SensorValues):
        return (type(source), tuple(source.selection) if source.selection else None)
    if type(source) in _WHOLE_SPACE_SOURCES:
        return (type(source),)
    if isinstance(source, mtx.query.GeomPairCollision):
        return (type(source), tuple(source.pairs))
    width, _ = _source_fill(source)
    return (type(source), tuple(source.selection or ()), width)


def _source_shape(source: object) -> tuple[int, ...]:
    if isinstance(source, (mtx.query.BodyDofPosition, mtx.query.BodyDofVelocity)):
        return (_Body.num_joint_dof_pos,)
    if isinstance(source, mtx.query.DofPosition):
        return (_Model.num_dof_pos,)
    if isinstance(source, mtx.query.DofVelocity):
        return (_Model.num_dof_vel,)
    if isinstance(source, mtx.query.ActuatorControls):
        return (_Model.num_actuators,)
    if isinstance(source, mtx.query.GeomPairCollision):
        return (len(source.pairs),)
    width, _ = _source_fill(source)
    return (len(source.selection or ()), width)


class _QueryProgram:
    """Fake native program: contiguous buffer, env-indexed row fill."""

    def __init__(self, sources: Mapping[str, object], fields: list[_QueryField], rows: int, total_width: int) -> None:
        self._sources = dict(sources)
        self.fields = fields
        self.buffer = np.zeros((rows, total_width), dtype=np.float32)
        self.execute_calls = 0

    def execute(self, data: _Data, env_ids: np.ndarray | None = None) -> "_QueryProgram":
        self.execute_calls += 1
        rows = range(self.buffer.shape[0]) if env_ids is None else (int(row) for row in env_ids)
        for row in rows:
            self._fill_row(data, row)
        return self

    def _fill_row(self, data: _Data, row: int) -> None:
        values = data.values[row, None]
        for field in self.fields:
            source = self._sources[field.name]
            region = self.buffer[row, field.offset : field.offset + field.size]
            if isinstance(source, mtx.query.BodyDofPosition):
                region[:] = np.concatenate((values + 1.0, values + 2.0))
            elif isinstance(source, mtx.query.BodyDofVelocity):
                region[:] = np.concatenate((values + 3.0, values + 4.0))
            elif type(source) in _WHOLE_SPACE_SOURCES:
                region[:] = _WHOLE_SPACE_SOURCES[type(source)](data, row)
            elif type(source) in _GEOM_SOURCES:
                width, base = _GEOM_SOURCES[type(source)]
                for slot, index in enumerate(source.selection or ()):
                    region[slot * width : (slot + 1) * width] = values + _GEOM_OFFSETS[index] + base
            elif type(source) in _SITE_SOURCES:
                width, base = _SITE_SOURCES[type(source)]
                for slot, name in enumerate(source.selection or ()):
                    offset = _SITE_OFFSETS[name]
                    region[slot * width : (slot + 1) * width] = values + offset + base
            elif isinstance(source, mtx.query.GeomPairCollision):
                region[:] = np.asarray([data.values[row] > 0.5] + [False] * (len(source.pairs) - 1), dtype=np.float32)
            else:
                width, base = _LINK_SOURCES[type(source)]
                for slot, index in enumerate(source.selection or ()):
                    region[slot * width : (slot + 1) * width] = values + index + base


class _QueryPlan:
    """Fake native plan: contiguous layout, identical-source dedup."""

    def __init__(self, sources: Mapping[str, object]) -> None:
        self._sources = dict(sources)
        self.programs: list[_QueryProgram] = []
        self.fields: list[_QueryField] = []
        self.total_width = 0
        regions: dict[tuple, int] = {}
        for name, source in sources.items():
            identity = _source_identity(source)
            offset = regions.get(identity)
            if offset is None:
                offset = self.total_width
                regions[identity] = offset
                self.total_width += int(np.prod(_source_shape(source), dtype=np.int64))
            self.fields.append(_QueryField(name, _source_shape(source), offset, self._source_size(source)))

    @staticmethod
    def _source_size(source: object) -> int:
        return int(np.prod(_source_shape(source), dtype=np.int64))

    def allocate(self, data: _Data) -> _QueryProgram:
        program = _QueryProgram(self._sources, self.fields, data.shape[0], self.total_width)
        self.programs.append(program)
        return program


class _Model:
    num_dof_pos = 2
    num_dof_vel = 2
    num_actuators = 2

    def __init__(self) -> None:
        self.body = _Body()
        self.links = (_Link(2, "root"), _Link(7, "foot"))
        self._links = {link.name: link for link in self.links}
        self.reports = SimpleNamespace(contact_forces=False)
        self.sensors = SimpleNamespace(names=())
        self.plans: list[_QueryPlan] = []
        self.calls: list[str] = []
        self.sites = (
            _PoseObject(1, "tip", 40.0, self.calls, "site"),
            _PoseObject(2, "heel", 70.0, self.calls, "site"),
        )
        self._sites = {site.name: site for site in self.sites}
        self.geoms = (
            _PoseObject(4, "ball", 50.0, self.calls, "geom"),
            _PoseObject(5, "hand", 60.0, self.calls, "geom"),
        )
        self._geoms = {geom.name: geom for geom in self.geoms}

    def get_body(self, name: str) -> _Body:
        if name != "robot":
            raise KeyError(name)
        return self.body

    def get_actuator(self, name: str) -> _Actuator | None:
        return _Actuator(name) if name in ("a", "b") else None

    def get_link(self, name: str) -> _Link:
        return self._links[name]

    def get_site(self, name: str) -> _PoseObject | None:
        return self._sites.get(name)

    def get_geom(self, name: str) -> _PoseObject | None:
        return self._geoms.get(name)

    def get_contact_query(self, data: _Data) -> _ContactQuery:
        return _ContactQuery(data, self.calls)

    def compile_query(self, fields: Mapping[str, object]) -> _QueryPlan:
        plan = _QueryPlan(fields)
        self.plans.append(plan)
        return plan


def _entity_map() -> SceneEntityMap:
    return SceneEntityMap(
        entities={"robot": EntityNames(links={"root": "root", "foot": "foot"})},
        root_links={"robot": "robot"},
        actuator_names=("a", "b"),
    )


def _queries():
    links = ("root", "foot")
    return {
        "dof_pos": BodyJointPositionQuery(selection=BodySelector("robot")),
        "dof_pos_alias": BodyJointPositionQuery(selection=BodySelector("robot")),
        "tracked_pos": LinkPositionQuery(selection=LinkSelector(entity=None, names=links)),
        "tracked_quat": LinkQuaternionQuery(selection=LinkSelector(entity=None, names=links)),
        "tracked_ang_vel": LinkAngularVelocityQuery(selection=LinkSelector(entity=None, names=links)),
        "contacts": LinkNetContactForceQuery(selection=LinkSelector(entity=None, names=links)),
    }


def test_motrixsim_provider_reads_joint_dof_positions_and_velocities() -> None:
    compiled = compile_read_program(
        _Model(),
        _Data([0.0, 1.0]),
        {
            "dof_pos": BodyJointPositionQuery(selection=BodySelector("robot")),
            "dof_vel": BodyJointVelocityQuery(selection=BodySelector("robot")),
        },
        entity_map=_entity_map(),
    )

    compiled.execute()

    np.testing.assert_array_equal(compiled["dof_pos"], [[1.0, 2.0], [2.0, 3.0]])
    np.testing.assert_array_equal(compiled["dof_vel"], [[3.0, 4.0], [4.0, 5.0]])


def test_motrixsim_provider_compiles_stable_aliases_and_one_batch_query_plan() -> None:
    model = _Model()
    source = _Data([0.0, 1.0, 2.0, 3.0])
    compiled = compile_read_program(model, source, _queries(), entity_map=_entity_map())

    # Aliases serve the same arena storage as one physical read.
    assert compiled["dof_pos"] is compiled["dof_pos_alias"]
    assert not hasattr(compiled, "arena")
    assert compiled["dof_pos"].dtype == torch.float32
    assert np.shares_memory(compiled["tracked_pos"].numpy(), model.plans[0].programs[0].buffer)
    assert compiled.arena_bytes == 4 * 34 * 4
    assert compiled["tracked_pos"].shape[1:] == (2, 3)
    assert compiled["tracked_quat"].shape[1:] == (2, 4)
    assert compiled["tracked_ang_vel"].shape[1:] == (2, 3)
    assert compiled["contacts"].shape[1:] == (2, 6)
    assert model.reports.contact_forces
    assert compiled.arena_bytes == model.plans[0].programs[0].buffer.nbytes

    compiled.execute()
    np.testing.assert_array_equal(compiled["dof_pos"], [[1, 2], [2, 3], [3, 4], [4, 5]])
    np.testing.assert_array_equal(compiled["tracked_pos"][:, :, 0], [[2, 7], [3, 8], [4, 9], [5, 10]])
    np.testing.assert_array_equal(compiled["tracked_quat"][:, :, 0], [[12, 17], [13, 18], [14, 19], [15, 20]])
    assert model.plans[0].programs[0].execute_calls == 1


def test_motrixsim_provider_partial_read_scatter_preserves_other_rows_and_view_identity() -> None:
    model = _Model()
    source = _Data([0.0, 1.0, 2.0, 3.0])
    compiled = compile_read_program(model, source, _queries(), entity_map=_entity_map())
    compiled.execute()
    dof_pos = compiled["dof_pos"]
    before = dof_pos.clone()
    tracked_before = compiled["tracked_pos"].clone()

    source.values[[3, 1]] = [100.0, 200.0]
    compiled.execute(torch.tensor([3, 1], dtype=torch.int64))

    assert compiled["dof_pos"] is dof_pos
    np.testing.assert_array_equal(dof_pos[0], before[0])
    np.testing.assert_array_equal(dof_pos[2], before[2])
    np.testing.assert_array_equal(dof_pos[3], [101.0, 102.0])
    np.testing.assert_array_equal(dof_pos[1], [201.0, 202.0])
    np.testing.assert_array_equal(compiled["tracked_pos"][0], tracked_before[0])
    np.testing.assert_array_equal(compiled["tracked_pos"][2], tracked_before[2])
    assert model.plans[0].programs[0].execute_calls == 2  # one full-batch execution plus one partial-row execution
    np.testing.assert_array_equal(compiled["tracked_pos"][3, 0], [102.0, 102.0, 102.0])


def test_motrixsim_provider_uses_one_batch_query_as_zero_copy_authoritative_storage() -> None:
    links = ("root", "foot")
    model = _Model()
    compiled = compile_read_program(
        model,
        _Data([0.0, 1.0, 2.0, 3.0]),
        {
            "tracked_pos": LinkPositionQuery(selection=LinkSelector(entity=None, names=links)),
            "tracked_quat": LinkQuaternionQuery(selection=LinkSelector(entity=None, names=links)),
            "tracked_linear_vel": LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names=links)),
            "tracked_angular_vel": LinkAngularVelocityQuery(selection=LinkSelector(entity=None, names=links)),
            "root_quat": LinkQuaternionQuery(selection=LinkSelector(entity=None, names="root")),
        },
        entity_map=_entity_map(),
    )

    assert compiled.arena_bytes == 4 * 30 * 4
    assert compiled["root_quat"].shape[1:] == (4,)
    assert all(np.shares_memory(compiled[key].numpy(), model.plans[0].programs[0].buffer) for key in compiled.keys)

    compiled.execute()

    np.testing.assert_array_equal(compiled["tracked_pos"][:, :, 0], [[2, 7], [3, 8], [4, 9], [5, 10]])
    np.testing.assert_array_equal(compiled["root_quat"][:, 0], [12, 13, 14, 15])
    assert model.plans[0].programs[0].execute_calls == 1


@pytest.mark.parametrize(
    ("query_type", "width", "offset"),
    [
        (LinkPositionQuery, 3, 0.0),
        (LinkQuaternionQuery, 4, 10.0),
        (LinkLinearVelocityQuery, 3, 20.0),
        (LinkAngularVelocityQuery, 3, 30.0),
    ],
)
@pytest.mark.parametrize("num_envs", [1, 2])
def test_motrixsim_provider_aliases_identical_native_sources_and_singleton_tuple_retains_axis(
    query_type: type[LinkPositionQuery | LinkQuaternionQuery | LinkLinearVelocityQuery | LinkAngularVelocityQuery],
    width: int,
    offset: float,
    num_envs: int,
) -> None:
    compiled = compile_read_program(
        _Model(),
        _Data([0.0, 1.0][:num_envs]),
        {
            "root": query_type(selection=LinkSelector(entity=None, names="root")),
            "root_batch": query_type(selection=LinkSelector(entity=None, names=("root",))),
        },
        entity_map=_entity_map(),
    )

    assert compiled.arena_bytes == num_envs * width * 4
    compiled.execute()
    assert np.shares_memory(compiled["root"].numpy(), compiled["root_batch"].numpy())
    assert compiled["root"] is not compiled["root_batch"]
    assert compiled["root"].shape == (num_envs, width)
    assert compiled["root_batch"].shape == (num_envs, 1, width)
    np.testing.assert_array_equal(compiled["root"], compiled["root_batch"].reshape(num_envs, width))
    np.testing.assert_array_equal(compiled["root"], [[2 + offset] * width, [3 + offset] * width][:num_envs])


def test_motrixsim_provider_validates_query_and_read_contracts() -> None:
    with pytest.raises(ValueError, match="names must not be empty"):
        compile_read_program(
            _Model(),
            _Data([0.0, 1.0]),
            {"empty": LinkPositionQuery(selection=LinkSelector(entity=None, names=()))},
            entity_map=_entity_map(),
        )

    model = _Model()
    compiled = compile_read_program(
        model,
        _Data([0.0, 1.0]),
        {"dof_pos": BodyJointPositionQuery(selection=BodySelector("robot"))},
        entity_map=_entity_map(),
    )
    with pytest.raises(TypeError, match="integer tensor"):
        compiled.execute(np.asarray([0], dtype=np.int32))
    compiled.execute(torch.tensor([0, 0], dtype=torch.int64))  # native duplicates are idempotent
    assert compiled["dof_pos"].dtype == torch.float32
    # Torch views have no enforced read-only flag; the protected invariant is
    # that views alias the native arena storage instead of owning a copy.
    assert np.shares_memory(compiled["dof_pos"].numpy(), model.plans[0].programs[0].buffer)


def test_query_compiler_is_abstract() -> None:
    with pytest.raises(TypeError, match="abstract"):
        SimDataQueryCompiler()


def test_whole_space_reads_compile_and_execute() -> None:
    data = _Data(
        [1.0, 2.0],
        dof_pos=[[10.0, 11.0], [12.0, 13.0]],
        dof_vel=[[20.0, 21.0], [22.0, 23.0]],
        actuator_ctrls=[[30.0, 31.0], [32.0, 33.0]],
    )
    compiled = compile_read_program(
        _Model(),
        data,
        {
            "dof_pos": DofPositionQuery(),
            "dof_vel": DofVelocityQuery(),
            "actuator_ctrls": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None)),
        },
        entity_map=_entity_map(),
    )

    compiled.execute()

    np.testing.assert_allclose(compiled["dof_pos"], data.dof_pos)
    np.testing.assert_allclose(compiled["dof_vel"], data.dof_vel)
    np.testing.assert_allclose(compiled["actuator_ctrls"], data.actuator_ctrls)

    data.dof_pos[1] = [99.0, 99.0]
    compiled.execute(torch.tensor([1], dtype=torch.int64))

    np.testing.assert_allclose(compiled["dof_pos"][1], [99.0, 99.0])
    np.testing.assert_allclose(compiled["dof_pos"][0], [10.0, 11.0])


def test_site_and_geom_pose_queries_group_getter_fills() -> None:
    model = _Model()
    compiled = compile_read_program(
        model,
        _Data([0.0, 1.0, 2.0]),
        {
            "tip_pos": SitePositionQuery(selection=SiteSelector(entity=None, names=("tip",))),
            "tip_quat": SiteQuaternionQuery(selection=SiteSelector(entity=None, names=("tip",))),
            "ball_pos": GeomPositionQuery(selection=GeomSelector(entity=None, names=("ball",))),
            "ball_quat": GeomQuaternionQuery(selection=GeomSelector(entity=None, names=("ball",))),
        },
        entity_map=_entity_map(),
    )

    assert compiled["tip_pos"].shape[1:] == (1, 3)
    assert compiled["tip_quat"].shape[1:] == (1, 4)
    assert compiled["ball_pos"].shape[1:] == (1, 3)
    assert compiled["ball_quat"].shape[1:] == (1, 4)

    compiled.execute()

    np.testing.assert_allclose(compiled["tip_pos"][:, 0], [[40, 41, 42], [41, 42, 43], [42, 43, 44]])
    np.testing.assert_allclose(compiled["tip_quat"][:, 0, 0], [140, 141, 142])
    np.testing.assert_allclose(compiled["ball_pos"][:, 0], [[50, 51, 52], [51, 52, 53], [52, 53, 54]])
    np.testing.assert_allclose(compiled["ball_quat"][:, 0, 0], [150, 151, 152])
    # Site and geom pose queries all ride the native batch query.
    assert model.calls == []

    compiled.execute(torch.tensor([2], dtype=torch.int64))
    np.testing.assert_allclose(compiled["tip_pos"][2, 0], [42, 43, 44])
    np.testing.assert_allclose(compiled["tip_pos"][0, 0], [40, 41, 42])
    assert model.calls == []


def test_geom_linear_velocity_query_reads_world_frame_velocity() -> None:
    model = _Model()
    compiled = compile_read_program(
        model,
        _Data([0.0, 1.0, 2.0]),
        {"ball_lin_vel": GeomLinearVelocityQuery(selection=GeomSelector(entity=None, names=("ball",)))},
        entity_map=_entity_map(),
    )

    assert compiled["ball_lin_vel"].shape[1:] == (1, 3)

    compiled.execute()

    np.testing.assert_allclose(compiled["ball_lin_vel"][:, 0], [[53, 54, 55], [54, 55, 56], [55, 56, 57]])
    assert np.shares_memory(compiled["ball_lin_vel"].numpy(), model.plans[0].programs[0].buffer)

    compiled.execute(torch.tensor([2], dtype=torch.int64))
    np.testing.assert_allclose(compiled["ball_lin_vel"][2, 0], [55, 56, 57])
    np.testing.assert_allclose(compiled["ball_lin_vel"][0, 0], [53, 54, 55])


@pytest.mark.parametrize(
    ("query_type", "selector_type", "names", "width", "first_components"),
    [
        (SitePositionQuery, SiteSelector, ("heel", "tip"), 3, [70.0, 40.0]),
        (SiteQuaternionQuery, SiteSelector, ("heel", "tip"), 4, [170.0, 140.0]),
        (GeomPositionQuery, GeomSelector, ("hand", "ball"), 3, [60.0, 50.0]),
        (GeomQuaternionQuery, GeomSelector, ("hand", "ball"), 4, [160.0, 150.0]),
        (GeomLinearVelocityQuery, GeomSelector, ("hand", "ball"), 3, [63.0, 53.0]),
    ],
)
def test_site_and_geom_collection_reads_preserve_target_order_and_singleton_axis(
    query_type: type[
        SitePositionQuery | SiteQuaternionQuery | GeomPositionQuery | GeomQuaternionQuery | GeomLinearVelocityQuery
    ],
    selector_type: type[SiteSelector | GeomSelector],
    names: tuple[str, ...],
    width: int,
    first_components: list[float],
) -> None:
    model = _Model()
    data = _Data([0.0, 1.0])
    compiled = compile_read_program(
        model,
        data,
        {
            "selected": query_type(selection=selector_type(entity=None, names=names)),
            "singleton": query_type(selection=selector_type(entity=None, names=names[:1])),
        },
        entity_map=_entity_map(),
    )
    compiled.execute()

    assert compiled["selected"].shape == (2, 2, width)
    assert compiled["singleton"].shape == (2, 1, width)
    torch.testing.assert_close(
        compiled["selected"][:, :, 0], torch.tensor(first_components)[None, :] + torch.tensor([[0.0], [1.0]])
    )
    torch.testing.assert_close(compiled["singleton"], compiled["selected"][:, :1])
    assert np.shares_memory(compiled["selected"].numpy(), model.plans[0].programs[0].buffer)

    before = compiled["selected"].clone()
    data.values[1] = 10.0
    compiled.execute(torch.tensor([1], dtype=torch.int64))
    torch.testing.assert_close(compiled["selected"][0], before[0])
    torch.testing.assert_close(compiled["selected"][1], before[1] + 9.0)


@pytest.mark.parametrize(
    ("query_type", "selection", "kind"),
    [
        (SitePositionQuery, SiteSelector(entity=None, names=("tip", "missing")), "site"),
        (SiteQuaternionQuery, SiteSelector(entity=None, names=("tip", "missing")), "site"),
        (GeomPositionQuery, GeomSelector(entity=None, names=("ball", "missing")), "geom"),
        (GeomQuaternionQuery, GeomSelector(entity=None, names=("ball", "missing")), "geom"),
        (GeomLinearVelocityQuery, GeomSelector(entity=None, names=("ball", "missing")), "geom"),
    ],
)
def test_motrixsim_provider_rejects_unknown_site_and_geom_names(
    query_type: type[
        SitePositionQuery | SiteQuaternionQuery | GeomPositionQuery | GeomQuaternionQuery | GeomLinearVelocityQuery
    ],
    selection: SiteSelector | GeomSelector,
    kind: str,
) -> None:
    with pytest.raises(KeyError, match=f"unknown {kind} 'missing'"):
        compile_read_program(
            _Model(),
            _Data([0.0, 1.0]),
            {"selected": query_type(selection=selection)},
            entity_map=_entity_map(),
        )


def test_geom_pair_colliding_reads_boolean_pairs_as_float() -> None:
    model = _Model()
    data = _Data([0.0, 1.0])
    compiled = compile_read_program(
        model,
        data,
        {"colliding": GeomPairCollidingQuery(selection=GeomPairSelector((("hand", "ball"), ("ball", "hand"))))},
        entity_map=_entity_map(),
    )

    assert compiled["colliding"].shape[1:] == (2,)
    compiled.execute()

    np.testing.assert_allclose(compiled["colliding"], [[0.0, 0.0], [1.0, 0.0]])
    assert compiled["colliding"].dtype == torch.float32
    assert "contact_query" not in model.calls

    compiled.execute(torch.tensor([0], dtype=torch.int64))
    np.testing.assert_allclose(compiled["colliding"], [[0.0, 0.0], [1.0, 0.0]])


def test_collision_cartesian_and_explicit_pairs_alias_without_losing_order_or_metadata() -> None:
    model = _Model()
    pairs = (("hand", "ball"), ("hand", "hand"), ("ball", "ball"), ("ball", "hand"))
    declarations = {
        "explicit": GeomPairCollidingQuery(selection=GeomPairSelector(pairs)),
        "cartesian": GeomPairCollidingQuery(
            selection=GeomCartesianSelector(
                first=GeomSelector(entity=None, names=("hand", "ball")),
                second=GeomSelector(entity=None, names=("ball", "hand")),
            )
        ),
        "reversed": GeomPairCollidingQuery(selection=GeomPairSelector(pairs[::-1])),
    }
    compiled = compile_read_program(model, _Data([0.0, 1.0]), declarations, entity_map=_entity_map())
    compiled.execute()
    assert compiled["explicit"] is compiled["cartesian"]
    assert not np.shares_memory(compiled["explicit"].numpy(), compiled["reversed"].numpy())
    sources = tuple(model.plans[0]._sources.values())
    assert len(sources) == 2
    assert sources[0].pairs == [(5, 4), (5, 5), (4, 4), (4, 5)]
    assert sources[1].pairs == [(4, 5), (4, 4), (5, 5), (5, 4)]
    for key, declaration in declarations.items():
        assert compiled.query(key) is declaration


def test_geom_pair_colliding_query_validates_pair_structure() -> None:
    provider = (_Model(), _Data([0.0, 1.0]))
    for pairs in (
        ("hand", "ball"),
        (("hand", "ball", "floor"),),
        (("hand", 1),),
        (["hand", "ball"],),
        (("", "ball"),),
    ):
        with pytest.raises(TypeError, match="geom pairs"):
            compile_read_program(
                *provider,
                {"colliding": GeomPairCollidingQuery(selection=GeomPairSelector(pairs))},
                entity_map=_entity_map(),
            )
    with pytest.raises(ValueError, match="duplicate"):
        compile_read_program(
            *provider,
            {"colliding": GeomPairCollidingQuery(selection=GeomPairSelector((("hand", "ball"), ("hand", "ball"))))},
            entity_map=_entity_map(),
        )
    with pytest.raises(ValueError, match="at least one"):
        compile_read_program(
            *provider, {"colliding": GeomPairCollidingQuery(selection=GeomPairSelector(()))}, entity_map=_entity_map()
        )


def test_logical_names_do_not_collide_with_native_source_identifiers() -> None:
    model = _Model()
    declarations = {
        "read:1": LinkPositionQuery(selection=LinkSelector(entity=None, names="root")),
        "read:0": LinkQuaternionQuery(selection=LinkSelector(entity=None, names="foot")),
    }
    reads = compile_read_program(model, _Data([0.0, 1.0]), declarations, entity_map=_entity_map())
    reads.execute()
    assert reads.keys == tuple(declarations)
    assert reads.arena_bytes == 2 * 7 * 4
    np.testing.assert_array_equal(reads["read:1"], [[2.0] * 3, [3.0] * 3])
    np.testing.assert_array_equal(reads["read:0"], [[17.0] * 4, [18.0] * 4])
    for key, declaration in declarations.items():
        assert reads.query(key) is declaration
