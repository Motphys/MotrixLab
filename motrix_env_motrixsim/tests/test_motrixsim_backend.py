# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""MotrixSim backend: scene compilation, SimCfg plumbing, and reset behavior."""

import motrixsim as mtx
import numpy as np
import pytest
import torch

from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import SceneCfg, SceneCompiler
from motrix_env_core.config.scene.base import BodyCfg, SceneObjsCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    ActuatorDampingQuery,
    ActuatorKpQuery,
    BodyAngularVelocityWrite,
    BodyJointPositionLimitsQuery,
    BodyJointPositionQuery,
    BodyJointVelocityQuery,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    DofPositionLimitsQuery,
    DofPositionQuery,
    DofVelocityQuery,
    GeomSpecsQuery,
    JointPositionQuery,
    JointPositionWrite,
    JointVelocityQuery,
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
)
from motrix_env_core.sim.registry import get_sim_backend_type, list_sim_backends
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, JointVelocityWrite
from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler
from motrix_env_motrixsim.runtime import MotrixSimBackend


def _make_backend(scene: SceneCfg, sim: SimCfg, *, num_envs: int) -> MotrixSimBackend:
    """Construction compiles the scene inside the backend."""
    return MotrixSimBackend(scene, sim, num_envs)


def test_scene_compiler_is_an_abstract_backend_boundary():
    with pytest.raises(TypeError):
        SceneCompiler()

    assert isinstance(MotrixSimSceneCompiler(), SceneCompiler)
    assert MotrixSimSceneCompiler().compile(SceneCfg(), SimCfg()) is not None


def test_motrixsim_backend_is_registered():
    # Test modules register their own fake backends into the same registry.
    assert set(list_sim_backends()) >= {"motrixsim"}

    with pytest.raises(ValueError, match="Unknown sim backend 'unknown'"):
        get_sim_backend_type("unknown")


def test_sim_cfg_configures_msd_world_before_build():
    cfg = SimCfg(
        dt=0.005,
        solver_iterations=3,
        solver_tolerance=1e-4,
        gravity=(0.0, 0.0, -3.0),
    )

    model = MotrixSimSceneCompiler().compile(SceneCfg(), cfg)
    options = model.options

    assert options.timestep == pytest.approx(0.005)
    assert options.max_iterations == 3
    assert options.solver_tolerance == pytest.approx(1e-4)
    assert options.gravity.tolist() == pytest.approx([0.0, 0.0, -3.0])


class _ResettableSceneData:
    def __init__(self) -> None:
        self.reset_models = []

    def reset(self, model) -> None:
        self.reset_models.append(model)


def test_motrixsim_runtime_reset_restores_default_state():
    backend = _make_backend(SceneCfg(), SimCfg(), num_envs=2)
    model = backend.compile_model([])
    assert model.entity_map is backend.entity_map

    assert backend.num_dof_pos == 0
    assert backend.num_dof_vel == 0
    assert backend.num_actuators == 0
    assert model.entity_map.actuator_names == ()

    # A scene without DOF resets to backend defaults without any value channels.
    program = backend.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))}, reset=True)
    assert program.buffer("ctrl").shape == (2, 0)
    program.execute(torch.tensor([0, 1], dtype=torch.int64))
    reads = backend.compile_reads({"ctrl": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None))})
    reads.execute()
    assert reads["ctrl"].shape == (2, 0)
    reads.execute(torch.tensor([1], dtype=torch.int64))
    assert reads["ctrl"].numel() == 0


def test_body_joint_position_limits_follow_body_joint_dof_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("g1-wbt-dance", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    body_name = cfg.scene.objs.robot.resolved_base_link_name
    query = BodyJointPositionLimitsQuery(selection=BodySelector(entity=None, names=body_name))
    model = backend.compile_model([query])
    limits = query.resolve(model, context="body limits")
    assert limits.shape[-1] == 2
    lower, upper = limits.unbind(-1)
    body = backend._model.get_body(body_name)

    expected = np.concatenate(
        [np.asarray(joint.range, dtype=np.float32).reshape(-1, 2) for joint in body.joints],
        axis=0,
    )
    np.testing.assert_array_equal(lower, expected[:, 0])
    np.testing.assert_array_equal(upper, expected[:, 1])
    assert lower.shape == (body.num_joint_dof_pos,)


def test_initial_queries_bake_configured_snapshot():
    from motrix_env_core import registry
    from motrix_env_core.sim.model import (
        InitialBasePositionQuery,
        InitialBaseQuaternionQuery,
        InitialBodyJointPositionQuery,
        InitialLinkQuaternionQuery,
    )
    from motrix_env_core.sim.selection.link import LinkSelector

    cfg = registry.make_env_config("g1-wbt-dance", mode="play")
    robot = cfg.scene.objs.robot
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    joints = InitialBodyJointPositionQuery(BodySelector("robot"))
    links = InitialLinkQuaternionQuery(LinkSelector("robot"))
    position = InitialBasePositionQuery(BodySelector("robot"))
    rotation = InitialBaseQuaternionQuery(BodySelector("robot"))
    model = backend.compile_model([joints, links, position, rotation])
    engine_body = backend._model.get_body(robot.resolved_base_link_name)
    by_joint = dict(zip(robot.key_pose.joint_names, robot.key_pose.poses[robot.init_key_pose]))
    np.testing.assert_allclose(
        joints.resolve(model, context="init joints"), [by_joint[j.name] for j in engine_body.joints]
    )
    quats = links.resolve(model, context="init links")
    assert quats.shape == (len(engine_body.links), 4)
    np.testing.assert_allclose(np.linalg.norm(quats, axis=-1), 1.0, rtol=1e-5)
    assert position.resolve(model, context="init base").shape == (3,)
    np.testing.assert_allclose(np.linalg.norm(rotation.resolve(model, context="init rotation")), 1.0, rtol=1e-5)


def test_dof_position_limits_follow_global_dof_position_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-humanoid-walk", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    query = DofPositionLimitsQuery()
    model = backend.compile_model([query])
    limits = query.resolve(model, context="dof limits")
    assert limits.shape == (backend.num_dof_pos, 2)
    lower, upper = limits.unbind(-1)

    assert lower.shape == upper.shape == (backend.num_dof_pos,)
    assert bool(torch.isneginf(lower[:7]).all())
    assert bool(torch.isposinf(upper[:7]).all())
    for joint in backend._model.joints:
        limits = np.asarray(joint.range, dtype=np.float32).reshape(-1, 2)
        position_slice = slice(joint.dof_pos_index, joint.dof_pos_index + joint.num_dof_pos)
        np.testing.assert_array_equal(lower[position_slice], limits[:, 0])
        np.testing.assert_array_equal(upper[position_slice], limits[:, 1])


def test_finger_zero_depth_contact_steps_without_solver_failure() -> None:
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-turn-easy")
    model = MotrixSimSceneCompiler().compile(cfg.scene, cfg.sim)
    data = mtx.SceneData(model, batch=[1])
    # This captured state reaches a zero-depth contact on the second substep.
    qpos = np.array([[0.29978949, -0.8047815, 0.09507811, 0.27580708, 0, 0.2943909, 0, 0, 0, 1]], dtype=np.float32)
    qvel = np.array([[4.423561, 1.3571916, 1.3083084e-5, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    data.reset(model, qpos, qvel)
    data.actuator_ctrls = np.array([[0.9125488, -0.9831114]], dtype=np.float32)
    status = np.empty(1, dtype=np.int32)

    model.step_n(data, cfg.sim_substeps, result=status)

    assert status[0] == 0
    assert np.isfinite(data.dof_pos).all()
    assert np.isfinite(data.dof_vel).all()


def test_geom_specs_include_only_declared_names_in_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-turn-easy", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    query = GeomSpecsQuery(selection=GeomSelector(entity=None, names=("target_geom", "cap1")))
    model = backend.compile_model([query])
    specs = query.resolve(model, context="geometry")

    assert tuple(specs) == ("target_geom", "cap1")
    assert len(specs["target_geom"].local_pose) == 7
    assert specs["cap1"].size

    with pytest.raises(KeyError, match="Unknown geom 'missing'"):
        backend.compile_model([GeomSpecsQuery(selection=GeomSelector(entity=None, names=("missing",)))])


def test_actuator_params_support_declared_names_or_full_model_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("go2-walk-flat", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    all_names = tuple(actuator.name for actuator in backend._model.actuators)
    selected_names = (all_names[-1], all_names[0])
    all_kp = ActuatorKpQuery()
    selected_kp = ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=selected_names))
    selected_damping = ActuatorDampingQuery(selection=ActuatorSelector(entity=None, names=selected_names))
    model = backend.compile_model([all_kp, selected_kp, selected_damping])

    np.testing.assert_array_equal(
        all_kp.resolve(model, context="all_kp"),
        np.asarray([actuator.kp for actuator in backend._model.actuators], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        selected_kp.resolve(model, context="selected_kp"),
        np.asarray([backend._model.actuators[-1].kp, backend._model.actuators[0].kp], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        selected_damping.resolve(model, context="selected_damping"),
        np.asarray([backend._model.actuators[-1].kd, backend._model.actuators[0].kd], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="unknown name 'missing'"):
        backend.compile_model([ActuatorKpQuery(selection=ActuatorSelector(names=("missing",)))])


def test_named_joint_queries_follow_declared_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("go2-walk-flat", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    joints = tuple(joint.name for joint in backend._model.joints)[-3:][::-1]
    program = backend.compile_reads(
        {
            "all_pos": DofPositionQuery(),
            "all_vel": DofVelocityQuery(),
            "joint_pos": JointPositionQuery(selection=JointSelector(entity="robot", names=joints)),
            "joint_vel": JointVelocityQuery(selection=JointSelector(entity="robot", names=joints)),
        }
    )
    program.execute()

    position_indices = [backend._model.get_joint(name).dof_pos_index for name in joints]
    velocity_indices = [backend._model.get_joint(name).dof_vel_index for name in joints]
    np.testing.assert_array_equal(program["joint_pos"], program["all_pos"][:, position_indices])
    np.testing.assert_array_equal(program["joint_vel"], program["all_vel"][:, velocity_indices])


def test_named_joint_reset_follows_declared_order_and_partial_selection():
    from motrix_env_core import registry

    cfg = registry.make_env_config("go2-walk-flat", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    joints = tuple(joint.name for joint in backend._model.joints)[-3:][::-1]
    reset = backend.compile_writes(
        {
            "joints_position": JointPositionWrite(selection=JointSelector(entity=None, names=joints)),
            "joints_velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=joints)),
        },
        reset=True,
    )
    read = backend.compile_reads(
        {
            "position": JointPositionQuery(selection=JointSelector(entity="robot", names=joints)),
            "velocity": JointVelocityQuery(selection=JointSelector(entity="robot", names=joints)),
        }
    )
    reset.buffer("joints_position")[1] = torch.tensor([0.1, 0.2, 0.3])
    reset.buffer("joints_velocity")[1] = torch.tensor([0.4, 0.5, 0.6])

    reset.execute(torch.tensor([1], dtype=torch.int64))
    read.execute()

    np.testing.assert_allclose(read["position"][1], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(read["velocity"][1], [0.4, 0.5, 0.6])
    assert not np.allclose(read["position"][0], read["position"][1])


def test_full_dof_reset_preserves_unsorted_environment_id_values():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-spin", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 3)
    reset = backend.compile_writes(
        {
            "joint_position": JointPositionWrite(selection=JointSelector(entity=None, names=("hinge",))),
            "joint_velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=("hinge",))),
        },
        reset=True,
    )
    read = backend.compile_reads({"position": DofPositionQuery()})
    hinge_dof = backend._model.get_joint("hinge").dof_pos_index
    position = reset.buffer("joint_position")
    position[2] = torch.tensor([0.4])
    position[0] = torch.tensor([-0.4])

    reset.execute(torch.tensor([2, 0], dtype=torch.int64))
    read.execute()

    np.testing.assert_allclose(read["position"][2, hinge_dof], [0.4])
    np.testing.assert_allclose(read["position"][0, hinge_dof], [-0.4])


def test_body_dof_reset_matches_body_query_layout():
    from motrix_env_core import registry

    cfg = registry.make_env_config("g1-wbt-dance", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    reset = backend.compile_writes(
        {
            "body_position": JointPositionWrite(selection=JointSelector("robot")),
            "body_velocity": JointVelocityWrite(selection=JointSelector("robot")),
        },
        reset=True,
    )
    read = backend.compile_reads(
        {
            "position": BodyJointPositionQuery(selection=BodySelector("robot")),
            "velocity": BodyJointVelocityQuery(selection=BodySelector("robot")),
        }
    )
    position = reset.buffer("body_position")
    velocity = reset.buffer("body_velocity")
    position[0] = torch.linspace(-0.2, 0.2, position.shape[1], dtype=torch.float32)
    velocity[0] = torch.linspace(0.3, -0.3, velocity.shape[1], dtype=torch.float32)

    reset.execute(torch.tensor([0], dtype=torch.int64))
    read.execute(torch.tensor([0], dtype=torch.int64))

    np.testing.assert_allclose(read["position"][0], position[0])
    np.testing.assert_allclose(read["velocity"][0], velocity[0])


def test_reset_compilation_rejects_conflicting_targets():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-spin", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    with pytest.raises(ValueError, match="conflict"):
        backend.compile_writes(
            {
                "joint_position": JointPositionWrite(selection=JointSelector(entity=None, names=("hinge",))),
                "joint_position_again": JointPositionWrite(selection=JointSelector(entity=None, names=("hinge",))),
            },
            reset=True,
        )


def test_body_state_reset_is_visible_to_link_queries():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-humanoid-walk", mode="play")
    body = "torso"
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    reset = backend.compile_writes(
        {
            "body_position": BodyPositionWrite(selection=BodySelector(entity=None, names=(body,))),
            "body_rotation": BodyRotationWrite(selection=BodySelector(entity=None, names=(body,))),
            "body_linear_velocity": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=(body,))),
            "body_angular_velocity": BodyAngularVelocityWrite(selection=BodySelector(entity=None, names=(body,))),
        },
        reset=True,
    )
    read = backend.compile_reads(
        {
            "position": LinkPositionQuery(selection=LinkSelector(entity=None, names=body)),
            "rotation": LinkQuaternionQuery(selection=LinkSelector(entity=None, names=body)),
            "linear_velocity": LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names=body)),
            "angular_velocity": LinkAngularVelocityQuery(selection=LinkSelector(entity=None, names=body)),
        }
    )
    assert reset.buffer("body_position").shape == (1, 1, 3)
    assert reset.buffer("body_rotation").shape == (1, 1, 4)
    reset.buffer("body_position")[0, 0] = torch.tensor([1.0, 2.0, 3.0])
    reset.buffer("body_rotation")[0, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    reset.buffer("body_linear_velocity")[0, 0] = torch.tensor([0.1, 0.2, 0.3])
    reset.buffer("body_angular_velocity")[0, 0] = torch.tensor([0.4, 0.5, 0.6])

    reset.execute(torch.tensor([0], dtype=torch.int64))
    read.execute()

    np.testing.assert_allclose(read["position"][0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(read["rotation"][0], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(read["linear_velocity"][0], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(read["angular_velocity"][0], [0.4, 0.5, 0.6])


def test_named_joint_queries_reject_unknown_joints():
    from motrix_env_core import registry

    cfg = registry.make_env_config("franka-open-cabinet", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    with pytest.raises(ValueError, match="unknown name 'missing'"):
        backend.compile_reads(
            {"joint_pos": JointPositionQuery(selection=JointSelector(entity="robot", names=("missing",)))}
        )
    # A globally existing cabinet joint is not owned by the robot entity.
    assert backend._model.get_joint("drawer_top_joint") is not None
    with pytest.raises(ValueError, match="unknown name 'drawer_top_joint'"):
        backend.compile_reads(
            {"joint_pos": JointPositionQuery(selection=JointSelector(entity="robot", names=("drawer_top_joint",)))}
        )
    # File-only finger bodies do not implicitly acquire a robot entity.
    finger_cfg = registry.make_env_config("dm-finger-spin", mode="play")
    finger = MotrixSimBackend(finger_cfg.scene, finger_cfg.sim, 1)
    with pytest.raises(ValueError, match="unknown entity 'robot'"):
        finger.compile_reads(
            {"joint_pos": JointPositionQuery(selection=JointSelector(entity="robot", names=("proximal",)))}
        )


def test_motrixsim_reset_program_validates_environment_ids():
    backend = _make_backend(SceneCfg(), SimCfg(), num_envs=2)
    program = backend.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))}, reset=True)

    with pytest.raises(TypeError, match="integer tensor"):
        program.execute(np.asarray([0], dtype=np.int32))
    with pytest.raises(IndexError, match="out of range"):
        program.execute(torch.tensor([2], dtype=torch.int64))
    with pytest.raises(ValueError, match="duplicates"):
        program.execute(torch.tensor([0, 0], dtype=torch.int64))


def test_sim_cfg_preserves_unspecified_solver_options():
    world = mtx.msd.World()
    world.simulate_option.constraint_solver_iterations = 7
    world.simulate_option.constraint_solver_tolerance = 2e-4

    MotrixSimSceneCompiler().configure_world(world, SimCfg(dt=0.01))
    options = world.build().options

    assert options.max_iterations == 7
    assert options.solver_tolerance == pytest.approx(2e-4)


def test_ctrl_targets_write_routes_named_actuators_through_native_plan():
    from motrix_env_core import registry

    cfg = registry.make_env_config("go2-walk-flat", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 3)
    actuator_names = tuple(actuator.name for actuator in backend._model.actuators)
    reordered = (actuator_names[-1], actuator_names[0])
    ctrl = backend.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None, names=reordered))})

    assert ctrl.buffer("ctrl").shape == (3, 2)
    ctrl.buffer("ctrl")[:] = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    ctrl.execute(torch.tensor([1], dtype=torch.int64))

    read = backend.compile_reads({"ctrl_values": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None))})
    read.execute()
    # The declared order defines the buffer layout: column 0 goes to the last
    # declared actuator, column 1 to the first. Full model order is read back.
    expected = np.zeros(len(actuator_names), dtype=np.float32)
    expected[[len(actuator_names) - 1, 0]] = [3.0, 4.0]
    np.testing.assert_allclose(read["ctrl_values"][1], expected)
    np.testing.assert_allclose(read["ctrl_values"][0], np.zeros(len(actuator_names), dtype=np.float32))


def test_partial_env_ids_leave_other_rows_untouched_with_native_writes():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-humanoid-walk", mode="play")
    body = "torso"
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    program = backend.compile_writes(
        {
            "body_position": BodyPositionWrite(selection=BodySelector(entity=None, names=(body,))),
            "body_rotation": BodyRotationWrite(selection=BodySelector(entity=None, names=(body,))),
        }
    )
    read = backend.compile_reads(
        {
            "position": LinkPositionQuery(selection=LinkSelector(entity=None, names=body)),
            "rotation": LinkQuaternionQuery(selection=LinkSelector(entity=None, names=body)),
        }
    )
    program.buffer("body_position")[1, 0] = torch.tensor([1.0, 2.0, 3.0])
    program.buffer("body_rotation")[1, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0])

    program.execute(torch.tensor([1], dtype=torch.int64))
    read.execute()

    np.testing.assert_allclose(read["position"][1], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(read["rotation"][1], [0.0, 0.0, 0.0, 1.0])
    assert not np.allclose(read["position"][0], [1.0, 2.0, 3.0])


def test_ctrl_targets_reject_duplicated_actuators_with_stable_message():
    from motrix_env_core import registry

    cfg = registry.make_env_config("go2-walk-flat", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    name = backend._model.actuators[0].name
    with pytest.raises(ValueError, match="both target actuator"):
        backend.compile_writes(
            {
                "first": CtrlTargetsWrite(selection=ActuatorSelector(entity=None, names=(name,))),
                "second": CtrlTargetsWrite(selection=ActuatorSelector(entity=None, names=(name,))),
            }
        )


def test_mixed_dof_and_native_writes_execute_in_one_program():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-humanoid-walk", mode="play")
    body = "torso"
    scene = SceneCfg(objs=SceneObjsCfg(robot=BodyCfg(model=MjcfFileCfg(file=cfg.scene.file), base_link_name=body)))
    backend = MotrixSimBackend(scene, cfg.sim, 2)
    program = backend.compile_writes(
        {
            "joint_position": JointPositionWrite(selection=JointSelector("robot")),
            "base_position": BodyPositionWrite(selection=BodySelector(entity=None, names=(body,))),
        }
    )
    read = backend.compile_reads(
        {
            "joint_pos": BodyJointPositionQuery(selection=BodySelector("robot")),
            "position": LinkPositionQuery(selection=LinkSelector(entity=None, names=body)),
        }
    )
    program.buffer("joint_position")[0] = 0.0
    program.buffer("base_position")[0, 0] = torch.tensor([0.5, -0.5, 1.5])

    program.execute(torch.tensor([0], dtype=torch.int64))
    read.execute(torch.tensor([0], dtype=torch.int64))

    # Joint scatter and the native body write land in the same
    # step, and forward kinematics still refreshes link poses once.
    np.testing.assert_allclose(read["position"][0], [0.5, -0.5, 1.5])
    np.testing.assert_allclose(read["joint_pos"][0], program.buffer("joint_position")[0])


def test_read_views_alias_arena_and_stay_conventionally_read_only():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-spin", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    program = backend.compile_reads({"all_pos": DofPositionQuery()})
    program.execute()

    tensor = program.view("all_pos")
    arena = program._native.program.buffer
    # Zero-copy contract: the public tensor aliases the private arena storage
    # (the read program rewrites it in place), never a copy.
    arena_start = arena.__array_interface__["data"][0]
    arena_end = arena_start + arena.nbytes
    assert arena_start <= tensor.data_ptr() < arena_end
    # The backing numpy views stay non-writeable; torch cannot carry that
    # flag, so the read-only contract is documented on ``view``.
    assert all(not view.flags.writeable for view in program._native_views.values())
