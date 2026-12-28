# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compiler SPI: decorated actuator axes align across model/read/write compilers."""

from pathlib import Path

import numpy as np
import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene.base import BodyCfg, SceneCfg, SceneObjsCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.model import (
    ActuatorControlRangeQuery,
    ActuatorDampingQuery,
    ActuatorForceRangeQuery,
    ActuatorKpQuery,
    ActuatorType,
    ActuatorTypeQuery,
)
from motrix_env_core.sim.read import ActuatorCtrlQuery, LinkPositionQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import CtrlTargetsWrite

mtx = pytest.importorskip("motrixsim")

from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler  # noqa: E402
from motrix_env_motrixsim.sim_data import compile_read_program  # noqa: E402
from motrix_env_motrixsim.write_compiler import MotrixSimWriteCompiler  # noqa: E402
from motrix_env_motrixsim_common.model import MotrixSimModelCompiler, build_scene_entity_map  # noqa: E402


@pytest.fixture
def decorated_model(tmp_path: Path):
    source = tmp_path / "actuated.xml"
    # Actuator order deliberately differs from joint order, and names do not
    # match their transmission targets: selectors must index the actuator axis.
    source.write_text("""<mujoco><worldbody>
      <body name="base">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="tip" pos="0 0 1">
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </body>
    </worldbody><actuator>
      <motor name="tip_drive" joint="slide" ctrlrange="-2 3" forcerange="-5 7"/>
      <position name="root_drive" joint="hinge" kp="13" kv="2"/>
    </actuator></mujoco>""")
    model_file = MjcfFileCfg(file=source)

    @configclass
    class Objects(SceneObjsCfg):
        first: BodyCfg = BodyCfg(model=model_file, base_link_name="base", prefix="left_", suffix="_a")
        second: BodyCfg = BodyCfg(model=model_file, base_link_name="base", prefix="right_", suffix="_b")

    scene = SceneCfg(objs=Objects())
    scene_compiler = MotrixSimSceneCompiler()
    native = scene_compiler.compile(scene, SimCfg())
    model = MotrixSimModelCompiler(
        native, build_scene_entity_map(native, scene, scene_compiler.entity_actuator_names)
    ).compile(scene, [])
    return native, model


def test_decorated_actuator_names_are_body_scoped_and_keep_native_order(decorated_model) -> None:
    _, model = decorated_model
    for entity, prefix, suffix in (("first", "left_", "_a"), ("second", "right_", "_b")):
        names = model.entity_map.entities[entity].actuators
        assert names == {
            "tip_drive": f"{prefix}tip_drive{suffix}",
            "root_drive": f"{prefix}root_drive{suffix}",
        }
        assert tuple(names.values()) == tuple(
            name for name in model.entity_map.actuator_names if name in names.values()
        )
        assert ActuatorSelector(entity, patterns=(".*_drive",)).resolve(model.entity_map) == tuple(names.values())
        assert ActuatorSelector(entity, names=("root_drive", "tip_drive")).resolve(model.entity_map) == (
            f"{prefix}root_drive{suffix}",
            f"{prefix}tip_drive{suffix}",
        )
        with pytest.raises(ValueError, match="root_drive"):
            ActuatorSelector(entity, names=(f"{prefix}root_drive{suffix}",)).resolve(model.entity_map)


def test_control_selection_read_write_alignment_and_legacy_full_axis(decorated_model) -> None:
    native, model = decorated_model
    data = mtx.SceneData(native, batch=[3])
    selection = ActuatorSelector("second", names=("root_drive", "tip_drive"))
    selected = selection.resolve(model.entity_map)
    queries = {
        "all": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None)),
        "selected": selection.ctrl,
        "exact": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None, names=selected)),
        "first": ActuatorSelector("first", patterns=(".*_drive",)).ctrl,
    }
    reads = compile_read_program(native, data, queries, entity_map=model.entity_map)
    writes = MotrixSimWriteCompiler(native, data, model.entity_map)
    full_write = writes.compile({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))})
    full_values = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    full_write.buffer("ctrl").copy_(full_values)
    full_write.execute()
    reads.execute()

    engine_names = model.entity_map.actuator_names
    indices = [engine_names.index(name) for name in selected]
    first_indices = [engine_names.index(name) for name in model.entity_map.entities["first"].actuators.values()]
    torch.testing.assert_close(reads["all"], full_values)
    torch.testing.assert_close(reads["selected"], full_values[:, indices])
    torch.testing.assert_close(reads["first"], full_values[:, first_indices])
    assert reads["all"].shape == (3, 4)
    assert reads["selected"].shape == (3, 2)
    assert reads["selected"].data_ptr() == reads["exact"].data_ptr()
    arena = reads._native.program.buffer
    assert np.shares_memory(reads["all"].numpy(), arena)
    assert np.shares_memory(reads["selected"].numpy(), arena)
    selected_view = reads["selected"]

    selected_write = writes.compile({"ctrl": selection.write.ctrl})
    selected_values = torch.tensor([[101.0, 102.0], [201.0, 202.0], [301.0, 302.0]])
    selected_write.buffer("ctrl").copy_(selected_values)
    selected_write.execute(torch.tensor([2, 0]))
    reads.execute(torch.tensor([2, 0]))
    expected = full_values.clone()
    expected[0, indices] = selected_values[0]
    expected[2, indices] = selected_values[2]
    torch.testing.assert_close(reads["all"], expected)
    torch.testing.assert_close(reads["selected"], expected[:, indices])
    torch.testing.assert_close(reads["first"], full_values[:, first_indices])
    assert reads["selected"] is selected_view


def test_native_link_reads_alias_concrete_targets_but_keep_order_rank_and_declarations(decorated_model) -> None:
    native, model = decorated_model
    data = mtx.SceneData(native, batch=[2])
    native.forward_kinematic(data)
    local = LinkSelector("second", names=("tip", "base"))
    targets = local.resolve(model.entity_map)
    declarations = {
        "local": LinkPositionQuery(selection=local),
        "engine": LinkPositionQuery(selection=LinkSelector(entity=None, names=targets)),
        "reversed": LinkPositionQuery(selection=LinkSelector(entity=None, names=targets[::-1])),
        "atomic": LinkPositionQuery(selection=LinkSelector(entity=None, names=targets[0])),
        "singleton": LinkPositionQuery(selection=LinkSelector("second", names=("tip",))),
    }
    assert declarations["local"] != declarations["engine"]
    reads = compile_read_program(native, data, declarations, entity_map=model.entity_map)
    reads.execute()

    assert reads["local"] is reads["engine"]
    assert not np.shares_memory(reads["local"].numpy(), reads["reversed"].numpy())
    torch.testing.assert_close(reads["local"], reads["reversed"].flip(1))
    assert reads["atomic"].shape == (2, 3)
    assert reads["singleton"].shape == (2, 1, 3)
    torch.testing.assert_close(reads["atomic"], reads["singleton"][:, 0])
    # Distinct logical ranks must not collapse to the same tensor; the native
    # arena can still deduplicate their identical underlying query sources.
    assert reads["atomic"] is not reads["singleton"]
    assert np.shares_memory(reads["atomic"].numpy(), reads["singleton"].numpy())
    assert reads.arena_bytes == 2 * (6 + 6 + 3) * 4
    for key, declaration in declarations.items():
        assert reads.query(key) is declaration


def test_selected_nominal_gains_ignore_unrelated_motor_and_keep_queries_strict(tmp_path: Path) -> None:
    source = tmp_path / "mixed.xml"
    source.write_text("""<mujoco><worldbody>
      <body name="base">
        <joint name="hinge" type="hinge"/>
        <geom type="sphere" size="0.1" mass="1"/>
      </body>
    </worldbody><actuator>
      <motor name="torque" joint="hinge"/>
      <position name="servo" joint="hinge" kp="17" kv="3"/>
    </actuator></mujoco>""")

    @configclass
    class Objects(SceneObjsCfg):
        robot: BodyCfg = BodyCfg(model=MjcfFileCfg(file=source), base_link_name="base", prefix="robot_", suffix="_1")

    scene = SceneCfg(objs=Objects())
    scene_compiler = MotrixSimSceneCompiler()
    native = scene_compiler.compile(scene, SimCfg())
    compiler = MotrixSimModelCompiler(
        native, build_scene_entity_map(native, scene, scene_compiler.entity_actuator_names)
    )
    servo = ActuatorSelector("robot", names=("servo",))
    kp_input, damping_input = servo.default_kp, servo.default_damping
    model = compiler.compile(scene, [kp_input, damping_input])
    torch.testing.assert_close(kp_input.resolve(model, context="servo kp"), torch.tensor([17.0]))
    torch.testing.assert_close(damping_input.resolve(model, context="servo damping"), torch.tensor([3.0]))
    motor = ActuatorSelector("robot", names=("torque",))
    for value_input in (motor.default_kp, motor.default_damping):
        with pytest.raises(ValueError, match="robot_torque_1"):
            compiler.compile(scene, [value_input])
    for query in (ActuatorKpQuery(), ActuatorDampingQuery()):
        with pytest.raises(ValueError, match="robot_torque_1"):
            compiler.compile(scene, [query])


def test_field_queries_preserve_decorated_selection_order_and_unbounded_ranges(decorated_model) -> None:
    native, initial = decorated_model
    selection = ActuatorSelector("second", names=("root_drive", "tip_drive"))
    queries = {
        "control": ActuatorControlRangeQuery(selection=selection),
        "force": ActuatorForceRangeQuery(selection=selection),
        "types": ActuatorTypeQuery(selection=selection),
        "all_types": ActuatorTypeQuery(selection=ActuatorSelector(entity=None)),
    }
    compiler = MotrixSimModelCompiler(native, initial.entity_map)
    model = compiler.compile(SceneCfg(), queries.values())
    for key, bounded in (("control", [-2.0, 3.0]), ("force", [-5.0, 7.0])):
        values = queries[key].resolve(model, context=key)
        assert values.shape == (2, 2)
        assert values.dtype == torch.float32
        torch.testing.assert_close(values, torch.tensor([[-torch.inf, torch.inf], bounded]))
    assert queries["types"].resolve(model, context="types") == (ActuatorType.POSITION, ActuatorType.MOTOR)
    assert len(queries["all_types"].resolve(model, context="all types")) == len(initial.entity_map.actuator_names)


def test_tendon_target_name_collision_is_not_registered_as_a_joint(tmp_path: Path) -> None:
    from motrix_env_core.sim.model import ActuatorJointPositionQuery

    source = tmp_path / "tendon.xml"
    # Joint and tendon namespaces can legally share a name. Transmission kind,
    # not target-name membership, decides whether an actuator owns a joint pose.
    source.write_text("""<mujoco><worldbody><body name="base">
      <joint name="hinge"/><geom type="sphere" size="0.1" mass="1"/>
      </body></worldbody><tendon><fixed name="hinge">
      <joint joint="hinge" coef="1"/></fixed></tendon><actuator>
      <motor name="tendon_drive" tendon="hinge"/>
      <position name="joint_drive" joint="hinge" kp="11" kv="2"/>
      </actuator></mujoco>""")
    scene = SceneCfg(objs=SceneObjsCfg(robot=BodyCfg(model=MjcfFileCfg(file=source), base_link_name="base")))
    scene_compiler = MotrixSimSceneCompiler()
    native = scene_compiler.compile(scene, SimCfg())
    entity_map = build_scene_entity_map(native, scene, scene_compiler.entity_actuator_names)
    assert entity_map.actuator_joint_targets == {"joint_drive": "hinge"}
    assert entity_map.entities["robot"].actuators == {
        "tendon_drive": "tendon_drive",
        "joint_drive": "joint_drive",
    }
    all_actuators = ActuatorSelector(entity=None)
    queries = {"types": ActuatorTypeQuery(selection=all_actuators), "range": all_actuators.default_range}
    model = MotrixSimModelCompiler(native, entity_map).compile(scene, queries.values())
    assert queries["types"].resolve(model, context="types") == (ActuatorType.MOTOR, ActuatorType.POSITION)
    torch.testing.assert_close(
        queries["range"].resolve(model, context="ranges"), torch.tensor([[-torch.inf, torch.inf]] * 2)
    )
    tendon = ActuatorSelector(entity=None, names=("tendon_drive",))
    with pytest.raises(ValueError, match="tendon_drive.*must target a single-DOF joint"):
        MotrixSimModelCompiler(native, entity_map).compile(scene, [ActuatorJointPositionQuery(selection=tendon)])


@pytest.mark.parametrize("actuators, error", [((), ValueError), (("missing",), ValueError)])
def test_control_exact_targets_reject_empty_and_unknown_names(decorated_model, actuators, error) -> None:
    native, model = decorated_model
    data = mtx.SceneData(native, batch=[1])
    with pytest.raises(error):
        compile_read_program(
            native,
            data,
            {"ctrl": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None, names=actuators))},
            entity_map=model.entity_map,
        )
