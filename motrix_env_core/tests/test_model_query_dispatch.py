# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import (
    ActuatorDampingQuery,
    ActuatorKpQuery,
    BodyJointNamesQuery,
    BodyJointPositionLimitsQuery,
    DofPositionLimitsQuery,
    GeomContactImpedanceQuery,
    GeomContactResponseQuery,
    GeomSpec,
    GeomSpecsQuery,
    InitialBasePositionQuery,
    InitialBaseQuaternionQuery,
    InitialBodyJointPositionQuery,
    InitialDofPositionQuery,
    InitialJointPositionQuery,
    InitialLinkQuaternionQuery,
    JointPositionLimitsQuery,
    KinematicTreeQuery,
    LinkCenterOfMassQuery,
    LinkInertiaQuery,
    LinkMassQuery,
    ModelQuery,
    SimModel,
    SimModelCompiler,
    TerrainHeightQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import SimWriteCompiler


class _DispatchCompiler(SimModelCompiler):
    """Record the typed hook every query dispatches to."""

    @property
    def entity_map(self) -> SceneEntityMap:
        return SceneEntityMap(
            entities={"robot": EntityNames(actuators={"first": "first", "second": "second"})},
            actuator_names=("first", "second"),
        )


@pytest.mark.parametrize(
    "query,hook,targets",
    [
        (
            GeomSpecsQuery(selection=GeomSelector(entity=None, names=("first", "second"))),
            "compile_geom_specs",
            (("first", "second"),),
        ),
        (
            BodyJointNamesQuery(selection=BodySelector(entity=None, names="body")),
            "compile_body_joint_names",
            ("body",),
        ),
        (
            BodyJointPositionLimitsQuery(selection=BodySelector(entity=None, names="body")),
            "compile_body_joint_position_limits",
            ("body",),
        ),
        (DofPositionLimitsQuery(), "compile_dof_position_limits", ()),
        (ActuatorKpQuery(), "compile_actuator_kp", (("first", "second"),)),
        (ActuatorDampingQuery(), "compile_actuator_damping", (("first", "second"),)),
        (LinkMassQuery(selection=LinkSelector(entity=None, names="body")), "compile_link_mass", ("body",)),
        (
            LinkCenterOfMassQuery(selection=LinkSelector(entity=None, names="body")),
            "compile_link_center_of_mass",
            ("body",),
        ),
        (GeomSelector(entity=None, names="geom").default_friction, "compile_geom_friction", ("geom",)),
        (GeomSelector(entity=None, names="geom").default_contact_response, "compile_geom_contact_response", ("geom",)),
        (
            GeomSelector(entity=None, names="geom").default_contact_impedance,
            "compile_geom_contact_impedance",
            ("geom",),
        ),
        (TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")), "compile_terrain_height", ("floor",)),
        (
            KinematicTreeQuery(selection=BodySelector(entity=None, names="robot")),
            "compile_kinematic_tree",
            ("robot",),
        ),
    ],
)
def test_model_queries_dispatch_to_typed_compiler_methods(query: ModelQuery, hook: str, targets: tuple) -> None:
    compiler = Mock(spec=SimModelCompiler)
    result = getattr(compiler, hook).return_value
    compiler.entity_map = _DispatchCompiler().entity_map
    assert query.compile_with(compiler) is result
    getattr(compiler, hook).assert_called_once_with(*targets)


@pytest.mark.parametrize("entity", [None, "robot"])
@pytest.mark.parametrize(
    "query,hook",
    [
        (GeomSpecsQuery, "compile_geom_specs"),
        (InitialLinkQuaternionQuery, "compile_initial_link_quaternion"),
        (LinkInertiaQuery, "compile_link_inertia"),
        (GeomContactResponseQuery, "compile_geom_contact_response"),
        (GeomContactImpedanceQuery, "compile_geom_contact_impedance"),
    ],
)
def test_collection_model_hooks_retain_whole_scalar_names(
    query: type[ModelQuery], hook: str, entity: str | None
) -> None:
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = SceneEntityMap(
        entities={"robot": EntityNames(links={"target": "engine_target"}, geoms={"target": "engine_target"})}
    )
    selector_type = (
        GeomSelector if query in (GeomSpecsQuery, GeomContactResponseQuery, GeomContactImpedanceQuery) else LinkSelector
    )
    selection = selector_type(entity=entity, names="target")
    declaration = query(selection=selection)
    declaration.compile_with(compiler)
    targets = "target" if entity is None else "engine_target"
    arguments = (targets,)
    getattr(compiler, hook).assert_called_once_with(*arguments)


@pytest.mark.parametrize("names,indices", [("b", 1), (("b",), [1]), (("b", "a"), [1, 0])])
def test_geom_defaults_follow_selection_and_size_write_order(
    names: str | tuple[str, ...], indices: int | list[int]
) -> None:
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = SceneEntityMap(entities={"robot": EntityNames(geoms={"a": "left", "b": "right"})})
    sizes = [(1.0, 2.0, 3.0), (0.5, 0.0, 0.0)]
    poses = [(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), (0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0)]
    compiler.compile_geom_specs.return_value = {
        "left": GeomSpec(sizes[0], poses[0], "box"),
        "right": GeomSpec(sizes[1], poses[1], "sphere"),
    }
    geoms = GeomSelector(names=names, preserve_order=True)
    torch.testing.assert_close(geoms.default_size.compile_with(compiler), torch.tensor(sizes)[indices])
    torch.testing.assert_close(geoms.default_local_pose.compile_with(compiler), torch.tensor(poses)[indices])
    writer = Mock(spec=SimWriteCompiler)
    writer.entity_map = compiler.entity_map
    geoms.write.size.compile_with(writer, "sizes")
    writer.compile_geom_size.assert_called_once_with("sizes", geoms.resolve(compiler.entity_map))


def test_geom_size_rejects_plane_without_blocking_local_pose() -> None:
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = SceneEntityMap()
    pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    compiler.compile_geom_specs.return_value = {"floor": GeomSpec((1.0, 2.0), pose, "plane")}
    floor = GeomSelector(entity=None, names="floor")
    with pytest.raises(ValueError, match="floor.*plane"):
        floor.default_size.compile_with(compiler)
    torch.testing.assert_close(floor.default_local_pose.compile_with(compiler), torch.tensor(pose))


@pytest.mark.parametrize("names", [("target",), ("target", "other")])
def test_terrain_query_rejects_collection_selections(names: tuple[str, ...]) -> None:
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = SceneEntityMap()
    declaration = TerrainHeightQuery(selection=GeomSelector(entity=None, names=names))
    with pytest.raises(ValueError, match="terrain selection requires names as a single string"):
        declaration.compile_with(compiler)
    assert compiler.mock_calls == []


def test_compiled_model_inputs_use_equal_declarations_not_logical_keys() -> None:
    gains = torch.tensor([2.0, 3.0])

    class GainCompiler(_DispatchCompiler):
        def __init__(self) -> None:
            self.targets: list[tuple[str, ...]] = []
            self.scenes: list[SceneCfg] = []

        def _begin_compile(self, scene: SceneCfg) -> None:
            self.scenes.append(scene)

        def compile_actuator_kp(self, actuator_names: tuple[str, ...]) -> torch.Tensor:
            self.targets.append(actuator_names)
            return gains

    query = ActuatorKpQuery(ActuatorSelector(names=("first", "second")))
    equivalent_target = ActuatorKpQuery()
    reversed_order = ActuatorKpQuery(ActuatorSelector(names=("second", "first")))
    compiler = GainCompiler()
    scene = SceneCfg()
    model = compiler.compile(scene, (query, query, equivalent_target, reversed_order))
    equal_input = ActuatorKpQuery(ActuatorSelector(names=("first", "second")))
    assert equal_input is not query
    assert equal_input.resolve(model, context="action") is gains
    assert equivalent_target.resolve(model, context="other") is gains
    assert tuple(model.query_values) == (query, equivalent_target, reversed_order)
    assert next(iter(model.query_values)) is query
    assert compiler.targets == [("first", "second"), ("first", "second"), ("second", "first")]
    assert compiler.scenes == [scene]
    compiler.compile(scene, (equivalent_target, query))
    assert compiler.targets == [
        ("first", "second"),
        ("first", "second"),
        ("second", "first"),
        ("first", "second"),
        ("first", "second"),
    ]
    assert compiler.scenes == [scene, scene]


@pytest.mark.parametrize(
    "query,hook,targets,value",
    [
        (InitialDofPositionQuery(), "compile_initial_dof_position", (), torch.zeros(12)),
        (InitialBasePositionQuery(), "compile_initial_base_position", ("r_base",), torch.ones(3)),
        (InitialBaseQuaternionQuery(), "compile_initial_base_quaternion", ("r_base",), torch.ones(4)),
        (InitialBodyJointPositionQuery(), "compile_initial_body_joint_position", ("r_base",), torch.zeros(5)),
        (
            InitialJointPositionQuery(JointSelector(names=("b", "a"))),
            "compile_initial_joint_position",
            (("r_b", "r_a"),),
            torch.ones(2),
        ),
        (
            InitialLinkQuaternionQuery(LinkSelector(names=("tip", "base"))),
            "compile_initial_link_quaternion",
            (("r_tip", "r_base"),),
            torch.ones(2, 4),
        ),
        (
            JointPositionLimitsQuery(JointSelector(names=("b", "a"))),
            "compile_joint_position_limits",
            (("r_b", "r_a"),),
            torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        ),
    ],
)
def test_initial_and_limit_facts_compile_targets_and_borrow_original_declarations(
    query: ModelQuery,
    hook: str,
    targets: tuple,
    value: torch.Tensor,
) -> None:
    entity_map = SceneEntityMap(
        entities={"robot": EntityNames(joints={"a": "r_a", "b": "r_b"}, links={"base": "r_base", "tip": "r_tip"})},
        root_links={"robot": "r_base"},
    )
    compiler = Mock(spec=SimModelCompiler)
    getattr(compiler, hook).return_value = value
    compiler.entity_map = entity_map
    assert query.compile_with(compiler) is value
    getattr(compiler, hook).assert_called_once_with(*targets)
    model = SimModel(entity_map=entity_map, query_values={query: value})
    assert query.resolve(model, context="reference") is value


@pytest.mark.parametrize(
    "kind,property_name,field,local_names",
    [
        ("joint", "armature", "joints", ("b", "a")),
        ("joint", "damping", "joints", ("b", "a")),
        ("joint", "friction_loss", "joints", ("b", "a")),
        ("actuator", "force_range", "actuators", ("b", "a")),
        ("link", "inertia", "links", ("b", "a")),
        ("geom", "contact_response", "geoms", ("b", "a")),
        ("geom", "contact_impedance", "geoms", ("b", "a")),
    ],
)
def test_parameter_selectors_compile_local_names_and_retain_original_query(
    kind: str, property_name: str, field: str, local_names: tuple[str, ...]
) -> None:
    from motrix_env_core.sim.selection.actuator import ActuatorSelector
    from motrix_env_core.sim.selection.joint import JointSelector
    from motrix_env_core.sim.selection.link import LinkSelector

    selectors = {"joint": JointSelector, "actuator": ActuatorSelector, "link": LinkSelector, "geom": GeomSelector}
    selector = selectors[kind]("robot", names=local_names)
    query = getattr(selector, f"default_{property_name}")
    names = EntityNames(**{field: {"a": "prefix_a_suffix", "b": "prefix_b_suffix"}})
    expected = ("prefix_b_suffix", "prefix_a_suffix")

    class ParameterCompiler(_DispatchCompiler):
        @property
        def entity_map(self) -> SceneEntityMap:
            return SceneEntityMap(entities={"robot": names})

        def compile_joint_armature(self, targets: tuple[str, ...]) -> tuple[str, ...]:
            return targets

        compile_joint_damping = compile_joint_armature
        compile_joint_friction_loss = compile_joint_armature
        compile_actuator_force_range = compile_joint_armature
        compile_link_inertia = compile_joint_armature
        compile_geom_contact_response = compile_joint_armature
        compile_geom_contact_impedance = compile_joint_armature

    compiled = ParameterCompiler().compile(SceneCfg(), (query,))
    assert query.resolve(compiled, context="event") == expected
    assert query.selection is selector
    write_compiler = Mock(spec=SimWriteCompiler)
    write_compiler.entity_map = compiled.entity_map
    fields = ("principal_moments", "principal_axes") if property_name == "inertia" else (property_name,)
    for field_name in fields:
        declaration = getattr(selector.write, field_name)
        declaration.compile_with(write_compiler, "parameter")
        getattr(write_compiler, f"compile_{kind}_{field_name}").assert_called_once_with("parameter", expected)
        assert declaration.selection is selector
    if kind in {"joint", "geom"}:
        exact = selectors[kind](entity=None, names=expected)
        assert type(query)(selection=exact).compile_with(ParameterCompiler()) == expected

    with pytest.raises(ValueError, match="Model query.*unknown name"):
        ParameterCompiler().compile(SceneCfg(), (type(query)(selection=selectors[kind](names=("prefix_a_suffix",))),))
