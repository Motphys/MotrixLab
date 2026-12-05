# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim backend: scene compilation, SimCfg plumbing, and reset behavior."""

import motrixsim as mtx
import numpy as np
import pytest
import torch

from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import SceneCfg, SceneCompiler
from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    ActuatorKdQuery,
    ActuatorKpQuery,
    BatchLinkNetContactForceQuery,
    BodyAngularVelocityWrite,
    BodyJointPositionLimitsQuery,
    BodyJointPositionQuery,
    BodyJointPositionWrite,
    BodyJointVelocityQuery,
    BodyLinearVelocityWrite,
    BodyLinkNetContactForceQuery,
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
    LinkNetContactForceQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
    SensorValuesQuery,
)
from motrix_env_core.sim.model import KinematicTreeQuery, SimModel
from motrix_env_core.sim.registry import create_sim_backend, list_sim_backends
from motrix_env_core.sim.write import BodyJointVelocityWrite, CtrlTargetsWrite, JointQuaternionWrite, JointVelocityWrite
from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler
from motrix_env_motrixsim.runtime import MotrixSimBackend


def _make_backend(scene: SceneCfg, sim: SimCfg, *, num_envs: int) -> MotrixSimBackend:
    """Construction compiles the scene inside the backend."""
    return MotrixSimBackend(scene, sim, num_envs)


def _resolve_core(scene: SceneCfg, sim: SimCfg) -> SimModel:
    return MotrixSimBackend(scene, sim, 1).model_compiler.compile(scene, {})


def test_scene_compiler_is_an_abstract_backend_boundary():
    with pytest.raises(TypeError):
        SceneCompiler()

    assert isinstance(MotrixSimSceneCompiler(), SceneCompiler)
    assert MotrixSimSceneCompiler().compile(SceneCfg(), SimCfg()) is not None


def test_motrixsim_backend_is_registered():
    # Test modules register their own fake backends into the same registry.
    assert set(list_sim_backends()) >= {"motrixsim"}

    with pytest.raises(ValueError, match="Unknown sim backend 'unknown'"):
        create_sim_backend("unknown")


def test_motrixsim_factory_defaults_to_cpu_and_rejects_other_device_types():
    assert create_sim_backend() is MotrixSimBackend
    with pytest.raises(ValueError, match="does not support simulation on meta"):
        create_sim_backend("motrixsim", "meta")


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


def test_motrixsim_runtime_reset_restores_default_state():
    backend = _make_backend(SceneCfg(), SimCfg(), num_envs=2)
    model = _resolve_core(SceneCfg(), SimCfg())

    assert backend.num_dof_pos == 0
    assert backend.num_dof_vel == 0
    assert backend.num_actuators == 0
    assert model.actuators == ()

    # A scene without DOF resets to backend defaults without any value channels.
    program = backend.compile_writes({"ctrl": CtrlTargetsWrite()}, reset=True)
    program.execute(torch.tensor([0, 1], dtype=torch.int64))


def test_body_joint_position_limits_follow_body_joint_dof_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("g1-wbt-dance", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    body_name = cfg.scene.objs.robot.resolved_base_link_name
    model = backend.model_compiler.compile(cfg.scene, {"limits": BodyJointPositionLimitsQuery(body=body_name)})
    lower, upper = model.others["limits"]
    body = backend.model.get_body(body_name)

    expected = np.concatenate(
        [np.asarray(joint.range, dtype=np.float32).reshape(-1, 2) for joint in body.joints],
        axis=0,
    )
    np.testing.assert_array_equal(lower, expected[:, 0])
    np.testing.assert_array_equal(upper, expected[:, 1])
    assert lower.shape == (body.num_joint_dof_pos,)


def test_bodies_bake_init_snapshot():
    from motrix_env_core import registry

    cfg = registry.make_env_config("g1-wbt-dance", mode="play")
    robot = cfg.scene.objs.robot
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    model = backend.model_compiler.compile(cfg.scene, {})

    body = model.bodies["robot"]
    engine_body = backend.model.get_body(robot.resolved_base_link_name)
    assert body.base_link_name == robot.resolved_base_link_name
    assert body.joint_names == tuple(joint.name for joint in engine_body.joints)
    assert body.link_names == tuple(link.name for link in engine_body.links)
    # Single-robot scene: the body scope covers the full actuator set.
    assert body.actuators == model.actuators

    # The init joint angles are the designated key pose permuted into the
    # engine body joint order.
    by_joint = dict(zip(robot.key_pose.joint_names, robot.key_pose.poses[robot.init_key_pose]))
    np.testing.assert_allclose(body.init_joint_pos, [by_joint[name] for name in body.joint_names])
    assert len(body.joint_pos_limits[0]) == len(body.joint_names)

    # FK snapshot: link-aligned arrays and unit quaternions at the default placement.
    assert body.init_link_positions.shape == (len(body.link_names), 3)
    assert body.init_link_quats.shape == (len(body.link_names), 4)
    np.testing.assert_allclose(np.linalg.norm(body.init_link_quats, axis=-1), 1.0, rtol=1e-5)
    assert body.init_base_position.shape == (3,)
    assert body.init_base_quat.shape == (4,)
    np.testing.assert_allclose(np.linalg.norm(body.init_base_quat), 1.0, rtol=1e-5)


def test_bodies_stay_empty_for_scene_without_body_objs():
    model = _resolve_core(SceneCfg(), SimCfg())

    assert model.bodies == {}


def test_dof_position_limits_follow_global_dof_position_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-humanoid-walk", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    model = backend.model_compiler.compile(cfg.scene, {"limits": DofPositionLimitsQuery()})
    lower, upper = model.others["limits"]

    assert lower.shape == upper.shape == (backend.num_dof_pos,)
    assert bool(torch.isneginf(lower[:7]).all())
    assert bool(torch.isposinf(upper[:7]).all())
    for joint in backend.model.joints:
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
    model = backend.model_compiler.compile(cfg.scene, {"geoms": GeomSpecsQuery(names=("target_geom", "cap1"))})

    assert tuple(model.others["geoms"]) == ("target_geom", "cap1")
    assert len(model.others["geoms"]["target_geom"].local_pose) == 7
    assert model.others["geoms"]["cap1"].size

    with pytest.raises(KeyError, match="Unknown geom 'missing'"):
        backend.model_compiler.compile(cfg.scene, {"geoms": GeomSpecsQuery(names=("missing",))})


def test_actuator_params_support_declared_names_or_full_model_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("go2-walk-flat", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    all_names = tuple(actuator.name for actuator in backend.model.actuators)
    selected_names = (all_names[-1], all_names[0])
    model = backend.model_compiler.compile(
        cfg.scene,
        {
            "all_kp": ActuatorKpQuery(),
            "selected_kp": ActuatorKpQuery(names=selected_names),
            "selected_kd": ActuatorKdQuery(names=selected_names),
        },
    )

    np.testing.assert_array_equal(
        model.others["all_kp"],
        np.asarray([actuator.kp for actuator in backend.model.actuators], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        model.others["selected_kp"],
        np.asarray([backend.model.actuators[-1].kp, backend.model.actuators[0].kp], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        model.others["selected_kd"],
        np.asarray([backend.model.actuators[-1].kd, backend.model.actuators[0].kd], dtype=np.float32),
    )

    with pytest.raises(KeyError, match="Unknown actuator 'missing'"):
        backend.model_compiler.compile(cfg.scene, {"kp": ActuatorKpQuery(names=("missing",))})


def test_named_joint_queries_follow_declared_order():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-spin", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    program = backend.compile_reads(
        {
            "all_pos": DofPositionQuery(),
            "all_vel": DofVelocityQuery(),
            "joint_pos": JointPositionQuery(joints=("hinge", "proximal", "distal")),
            "joint_vel": JointVelocityQuery(joints=("hinge", "proximal", "distal")),
        }
    )
    program.execute()

    position_indices = [backend.model.get_joint(name).dof_pos_index for name in ("hinge", "proximal", "distal")]
    velocity_indices = [backend.model.get_joint(name).dof_vel_index for name in ("hinge", "proximal", "distal")]
    np.testing.assert_array_equal(program["joint_pos"], program["all_pos"][:, position_indices])
    np.testing.assert_array_equal(program["joint_vel"], program["all_vel"][:, velocity_indices])


def test_named_joint_reset_follows_declared_order_and_partial_selection():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-spin", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    joints = ("hinge", "proximal", "distal")
    reset = backend.compile_writes(
        {"joints_position": JointPositionWrite(joints), "joints_velocity": JointVelocityWrite(joints)}, reset=True
    )
    read = backend.compile_reads(
        {
            "position": JointPositionQuery(joints=joints),
            "velocity": JointVelocityQuery(joints=joints),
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
        {"joint_position": JointPositionWrite(("hinge",)), "joint_velocity": JointVelocityWrite(("hinge",))},
        reset=True,
    )
    read = backend.compile_reads({"position": DofPositionQuery()})
    hinge_dof = backend.model.get_joint("hinge").dof_pos_index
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
    body = cfg.scene.objs.robot.resolved_base_link_name
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    reset = backend.compile_writes(
        {"body_position": BodyJointPositionWrite(body), "body_velocity": BodyJointVelocityWrite(body)}, reset=True
    )
    read = backend.compile_reads(
        {
            "position": BodyJointPositionQuery(body=body),
            "velocity": BodyJointVelocityQuery(body=body),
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
                "joint_position": JointPositionWrite(("hinge",)),
                "joint_position_again": JointPositionWrite(("hinge",)),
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
            "body_position": BodyPositionWrite((body,)),
            "body_rotation": BodyRotationWrite((body,)),
            "body_linear_velocity": BodyLinearVelocityWrite((body,)),
            "body_angular_velocity": BodyAngularVelocityWrite((body,)),
        },
        reset=True,
    )
    read = backend.compile_reads(
        {
            "position": LinkPositionQuery(link=body),
            "rotation": LinkQuaternionQuery(link=body),
            "linear_velocity": LinkLinearVelocityQuery(link=body),
            "angular_velocity": LinkAngularVelocityQuery(link=body),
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

    finger_cfg = registry.make_env_config("dm-finger-spin", mode="play")
    finger = MotrixSimBackend(finger_cfg.scene, finger_cfg.sim, 1)
    with pytest.raises(KeyError, match="unknown joint"):
        finger.compile_reads({"joint_pos": JointPositionQuery(joints=("missing",))})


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
    actuator_names = tuple(actuator.name for actuator in backend.model.actuators)
    reordered = (actuator_names[-1], actuator_names[0])
    ctrl = backend.compile_writes({"ctrl": CtrlTargetsWrite(reordered)})

    assert ctrl.buffer("ctrl").shape == (3, 2)
    ctrl.buffer("ctrl")[:] = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    ctrl.execute(torch.tensor([1], dtype=torch.int64))

    read = backend.compile_reads({"ctrl_values": ActuatorCtrlQuery()})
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
            "body_position": BodyPositionWrite((body,)),
            "body_rotation": BodyRotationWrite((body,)),
        }
    )
    read = backend.compile_reads({"position": LinkPositionQuery(link=body), "rotation": LinkQuaternionQuery(link=body)})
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
    name = backend.model.actuators[0].name
    with pytest.raises(ValueError, match="both target actuator"):
        backend.compile_writes(
            {
                "first": CtrlTargetsWrite((name,)),
                "second": CtrlTargetsWrite((name,)),
            }
        )


def test_mixed_dof_and_native_writes_execute_in_one_program():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-humanoid-walk", mode="play")
    body = "torso"
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    program = backend.compile_writes(
        {
            "joint_position": BodyJointPositionWrite(body),
            "base_position": BodyPositionWrite((body,)),
        }
    )
    read = backend.compile_reads(
        {"joint_pos": BodyJointPositionQuery(body=body), "position": LinkPositionQuery(link=body)}
    )
    program.buffer("joint_position")[0] = 0.0
    program.buffer("base_position")[0, 0] = torch.tensor([0.5, -0.5, 1.5])

    program.execute(torch.tensor([0], dtype=torch.int64))
    read.execute(torch.tensor([0], dtype=torch.int64))

    np.testing.assert_allclose(read["position"][0], [0.5, -0.5, 1.5])
    np.testing.assert_allclose(read["joint_pos"][0], program.buffer("joint_position")[0])


def test_read_views_alias_arena_and_stay_conventionally_read_only():
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-spin", mode="play")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    program = backend.compile_reads({"all_pos": DofPositionQuery()})
    program.execute()

    tensor = program.view("all_pos")
    arena = program._read.program.buffer
    # Zero-copy contract: the public tensor aliases the private arena storage
    # (the read program rewrites it in place), never a copy.
    arena_start = arena.__array_interface__["data"][0]
    arena_end = arena_start + arena.nbytes
    assert arena_start <= tensor.data_ptr() < arena_end
    # The backing numpy views stay non-writeable; torch cannot carry that
    # flag, so the read-only contract is documented on ``view``.
    assert not program._views["all_pos"].flags.writeable


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_control_snapshots_on_alternating_caller_streams():
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry

    cfg = registry.make_env_config("cartpole")
    cfg.sim.device = "cuda:0"
    device = torch.device(cfg.sim.device)
    backend = create_sim_backend("motrixsim", device)(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads({"ctrl": ActuatorCtrlQuery(), "alias": ActuatorCtrlQuery()})
    writes = backend.compile_writes({"ctrl": CtrlTargetsWrite()})
    controls = reads["ctrl"]
    assert controls is reads["alias"]
    reads.execute()
    expected = controls.clone()
    assert reads.arena_bytes == controls.numel() * controls.element_size()
    streams = [torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)]
    caller = torch.cuda.current_stream(device)
    for index, stream in enumerate(streams, 1):
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            writes.buffer("ctrl").fill_(index)
            writes.execute()
            torch.testing.assert_close(controls, expected)
            reads.execute(torch.tensor([1], device=device))
            expected[1] = index
            torch.testing.assert_close(controls, expected)
        caller.wait_stream(stream)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_control_staging_preserves_unselected_worlds():
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry

    cfg = registry.make_env_config("cartpole")
    cfg.sim.device = "cuda:0"
    backend = create_sim_backend("motrixsim", cfg.sim.device)(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads({"ctrl": ActuatorCtrlQuery()})
    controls = reads["ctrl"]
    writes = backend.compile_writes({"ctrl": CtrlTargetsWrite()})
    initial = controls.clone()
    writes.buffer("ctrl").copy_(initial + 1)
    torch.testing.assert_close(controls, initial)

    writes.execute(torch.tensor([1], device=backend.device))

    reads.execute()
    initial[1] += 1
    torch.testing.assert_close(controls, initial)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_partial_reset_publishes_kinematics_only_for_selected_worlds(tmp_path):
    pytest.importorskip("motrixsim.gpu")
    scene = tmp_path / "falling.xml"
    scene.write_text(
        '<mujoco><worldbody><body name="load" pos="0 0 1"><freejoint/>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    sim = SimCfg(device="cuda:0", gravity=(0, 0, -9.81), dt=0.01)
    backend = create_sim_backend("motrixsim", sim.device)(SceneCfg(file=scene), sim, 2)
    reads = backend.compile_reads({"xyz": LinkPositionQuery(link="load")})
    initial = reads["xyz"].clone()
    backend.step(5)
    reads.execute()
    falling = reads["xyz"].clone()
    assert (falling[:, 2] < initial[:, 2]).all()

    ids = torch.tensor([1], device=sim.device)
    backend.compile_writes({}, reset=True).execute(ids)
    reads.execute(ids)
    torch.testing.assert_close(reads["xyz"][0], falling[0], rtol=0, atol=0)
    torch.testing.assert_close(reads["xyz"][1], initial[1])


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_rejects_unsupported_contact_and_sensor_reads(tmp_path):
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core.config import configclass
    from motrix_env_core.config.scene.base import SceneSensorsCfg
    from motrix_env_core.config.scene.sensor import ActuatorForceSensorCfg, PinholeCameraCfg, RaycastCameraSensorCfg
    from motrix_env_core.sim.read import RaycastCameraImageQuery

    path = tmp_path / "sensors.xml"
    path.write_text("""<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body name="load"><joint name="z" type="slide"/><geom name="box" type="box" size=".1 .1 .1"/>
        <site name="tip"/></body></worldbody><actuator><motor name="motor" joint="z"/></actuator>
        <sensor><touch name="touch" site="tip"/>
        <contact name="hits" geom1="floor" geom2="box" data="found" num="1"/></sensor></mujoco>""")

    @configclass
    class Sensors(SceneSensorsCfg):
        force: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="motor")
        camera: RaycastCameraSensorCfg = RaycastCameraSensorCfg(
            site="tip", width=4, height=3, far=10, projection=PinholeCameraCfg(fx=4, fy=4, cx=2, cy=1.5)
        )

    sim = SimCfg(device="cuda:0")
    backend = create_sim_backend("motrixsim", sim.device)(SceneCfg(file=path, sensors=Sensors()), sim, 2)
    queries = {
        "body_force": BodyLinkNetContactForceQuery(body="load"),
        "link_force": LinkNetContactForceQuery(link="load"),
        "link_forces": BatchLinkNetContactForceQuery(links=("load",)),
        "touch_value": SensorValuesQuery(sensors=("touch",)),
        "contact_value": SensorValuesQuery(sensors=("hits",)),
        "actuator_force": SensorValuesQuery(sensors=("force",)),
        "camera_values": SensorValuesQuery(sensors=("camera",)),
        "depth_image": RaycastCameraImageQuery(sensor="camera"),
    }
    for key, query in queries.items():
        with pytest.raises(NotImplementedError, match=key):
            backend.compile_reads({key: query})


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_reads_and_writes_compose_in_caller_graph():
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry

    cfg = registry.make_env_config("cartpole")
    cfg.sim.device = "cuda:0"
    backend = create_sim_backend("motrixsim", cfg.sim.device)(cfg.scene, cfg.sim, 3)
    writes = backend.compile_writes({"ctrl": CtrlTargetsWrite()})
    reads = backend.compile_reads({"ctrl": ActuatorCtrlQuery()})
    value = writes.buffer("ctrl")
    after_full = torch.empty_like(value)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        writes.execute()
        reads.execute()
        after_full.copy_(reads["ctrl"])
        value.add_(2)
        writes.execute()
        reads.execute()
    for index in (0, 2):
        value.fill_(index + 1)
        graph.replay()
        torch.testing.assert_close(after_full, torch.full_like(value, index + 1))
        torch.testing.assert_close(reads["ctrl"], after_full + 2)


@pytest.mark.integration
@pytest.mark.parametrize("sim_device", ["cpu", "cuda:0"])
def test_partial_writes_route_rows_in_caller_order(sim_device):
    if sim_device.startswith("cuda"):
        if not torch.cuda.is_available():
            pytest.skip("requires NVIDIA CUDA")
        pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry

    cfg = registry.make_env_config("dm-finger-spin", mode="play")
    cfg.sim.device = sim_device
    device = torch.device(cfg.sim.device)
    backend = create_sim_backend("motrixsim", device)(cfg.scene, cfg.sim, 4)
    joints = ("distal", "hinge")
    program = backend.compile_writes({"position": JointPositionWrite(joints)}, reset=True)
    read = backend.compile_reads({"position": JointPositionQuery(joints=joints)})
    read.execute()
    expected = read["position"].clone()
    ids = torch.tensor([3, 0], device=device)
    compact = torch.tensor([[0.2, -0.1], [-0.4, 0.3]], device=device)
    program.buffer("position")[ids] = compact
    program.execute(ids)
    read.execute()
    expected[ids] = compact
    torch.testing.assert_close(read["position"], expected)
    with pytest.raises(ValueError, match="conflict"):
        backend.compile_writes({"a": JointPositionWrite(joints), "b": JointPositionWrite(("hinge",))})


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_ball_joint_write_normalizes_each_quaternion(tmp_path):
    pytest.importorskip("motrixsim.gpu")
    scene = tmp_path / "ball.xml"
    scene.write_text(
        '<mujoco><worldbody><body name="link"><joint type="ball" name="ball"/>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    device = torch.device("cuda:0")
    backend = create_sim_backend("motrixsim", device)(SceneCfg(file=scene), SimCfg(device=str(device)), 2)
    writes = backend.compile_writes({"ball": JointQuaternionWrite(("ball",))})
    reads = backend.compile_reads({"position": DofPositionQuery()})
    writes.buffer("ball")[:, 0] = torch.tensor([[0, 3, 0, 4], [0, 0, 0, 2]], device=device)
    writes.execute()
    reads.execute()
    torch.testing.assert_close(reads["position"], torch.tensor([[0, 0.6, 0, 0.8], [0, 0, 0, 1]], device=device))


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("name", ["go2-walk-flat", "go2-walk-rough"])
def test_warp_metadata_and_terrain_follow_simulation_device(name):
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry

    cfg = registry.make_env_config(name)
    cpu = create_sim_backend("motrixsim")(cfg.scene, cfg.sim, 1)
    cfg.sim.device = "cuda:0"
    device = torch.device(cfg.sim.device)
    backend = create_sim_backend("motrixsim", device)(cfg.scene, cfg.sim, 1)
    body = cfg.scene.objs.robot.resolved_base_link_name
    model = backend.compile_model({"tree": KinematicTreeQuery(body), "host": KinematicTreeQuery(body, "cpu")})
    assert (
        model.init_dof_pos.device
        == model.bodies["robot"].init_joint_pos.device
        == model.others["tree"].axes.device
        == device
    )
    assert model.others["host"].axes.device.type == "cpu"
    ids = torch.tensor([0])
    xy = torch.tensor([[[0.0, 0.0], [0.25, 0.25]]])
    expected = cpu.sample_terrain_height(cfg.ground_geom_name, ids, xy)
    actual = backend.sample_terrain_height(cfg.ground_geom_name, ids, xy)
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), expected, atol=5e-3, rtol=1e-3)
    with pytest.raises(KeyError, match="absent"):
        backend.sample_terrain_height("absent", ids, xy)


@pytest.fixture
def moving_heightfield_scene(tmp_path):
    scene = tmp_path / "moving_heightfield.xml"
    scene.write_text(
        """<mujoco>
        <asset>
          <hfield name="hill" size="2 2 3 .1" nrow="3" ncol="3" elevation="0 .1 .2 .1 .3 .5 .2 .5 1"/>
        </asset>
        <worldbody>
          <body name="platform" pos="10 20 3" euler="35 0 45">
            <joint name="lift" type="slide" axis="0 0 1"/>
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="terrain" type="hfield" hfield="hill" pos="1 0 .5"/>
          </body>
        </worldbody></mujoco>"""
    )
    return SceneCfg(file=scene)


def test_cpu_heightfield_samples_unsorted_worlds(moving_heightfield_scene):
    backend = MotrixSimBackend(moving_heightfield_scene, SimCfg(), 3)
    writes = backend.compile_writes({"lift": JointPositionWrite(("lift",))})
    writes.buffer("lift")[:, 0] = torch.tensor([0.0, -1.0, 2.0])
    writes.execute()
    points = torch.tensor([[[11.0, 20.0]], [[11.0, 21.0]]])
    expected = torch.cat(
        [
            backend.sample_terrain_height("terrain", torch.tensor([2]), points[:1]),
            backend.sample_terrain_height("terrain", torch.tensor([0]), points[1:]),
        ]
    )
    actual = backend.sample_terrain_height("terrain", torch.tensor([2, 0]), points)
    torch.testing.assert_close(actual, expected)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_heightfield_samples_live_transformed_worlds(moving_heightfield_scene):
    pytest.importorskip("motrixsim.gpu")
    cpu = create_sim_backend("motrixsim")(moving_heightfield_scene, SimCfg(), 3)
    warp_backend = create_sim_backend("motrixsim", "cuda:0")(moving_heightfield_scene, SimCfg(device="cuda:0"), 3)
    writes = [backend.compile_writes({"lift": JointPositionWrite(("lift",))}) for backend in (cpu, warp_backend)]
    ids = torch.tensor([0, 2])
    xy = torch.tensor([[[11.0, 20], [11, 21], [2, 0]], [[11, 20], [11, 19], [22, 40]]])

    for positions in (torch.zeros(3, 1), torch.tensor([[0.0], [-1.0], [2.0]])):
        for write in writes:
            write.buffer("lift").copy_(positions)
            write.execute()
        expected = cpu.sample_terrain_height("terrain", ids, xy)
        actual = warp_backend.sample_terrain_height("terrain", ids.flip(0), xy.flip(0))
        torch.testing.assert_close(actual.cpu().flip(0), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_keeps_captured_read_inputs_alive():
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry

    cfg = registry.make_env_config("cartpole")
    cfg.sim.device = "cuda:0"
    backend = create_sim_backend("motrixsim", cfg.sim.device)(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads({"cart_velocity": LinkLinearVelocityQuery(link="cart")})
    updates = backend.compile_writes({"slider": JointVelocityWrite(("slider",))})
    for speed in (0.5, -0.25, 1.0):
        updates.buffer("slider").fill_(speed)
        updates.execute()
        backend.step(1)
        reads.execute()
        velocity = reads["cart_velocity"]
        assert (velocity[:, 0] * speed > 0).all()
        torch.testing.assert_close(velocity[:, 1:], torch.zeros_like(velocity[:, 1:]))


@pytest.mark.integration
def test_cpu_empty_reset_restores_only_selected_worlds():
    from motrix_env_core import registry
    from motrix_env_core.sim.write import LinkMassWrite

    cfg = registry.make_env_config("cartpole")
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 2)
    reads = backend.compile_reads(
        {
            "q": DofPositionQuery(),
            "v": DofVelocityQuery(),
            "ctrl": ActuatorCtrlQuery(),
            "xyz": LinkPositionQuery(link="cart"),
        }
    )
    link = backend.model.get_link("cart")

    def snapshot():
        reads.execute()
        return {key: reads[key].clone() for key in reads.keys} | {
            "mass": torch.tensor(link.get_mass_override(backend.data))
        }

    initial = snapshot()
    writes = backend.compile_writes(
        {
            "q": JointPositionWrite(("slider",)),
            "v": JointVelocityWrite(("slider",)),
            "ctrl": CtrlTargetsWrite(),
            "mass": LinkMassWrite(("cart",)),
        }
    )
    for key in ("q", "v", "ctrl"):
        writes.buffer(key).fill_(0.5)
    writes.buffer("mass").copy_(initial["mass"].reshape(2, 1) + 1)
    writes.execute()
    changed = snapshot()
    reset = backend.compile_writes({}, reset=True)
    for mask in ([False, False], [True, False], [True, True]):
        selected = torch.tensor(mask)
        reset.execute(selected.nonzero().flatten())
        for key, value in snapshot().items():
            assert not torch.equal(initial[key], changed[key])
            torch.testing.assert_close(value[selected], initial[key][selected])
            torch.testing.assert_close(value[~selected], changed[key][~selected])


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("rotation_first", [False, True])
def test_warp_world_angular_velocity_follows_native_field_order(tmp_path, rotation_first):
    pytest.importorskip("motrixsim.gpu")
    path = tmp_path / "rotors.xml"
    path.write_text("""<mujoco><worldbody>
        <body name="a"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
        <body name="b" pos="1 0 0"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
        </worldbody></mujoco>""")
    results = []
    bodies = ("b", "a")
    fields = {"rotation": BodyRotationWrite(bodies), "omega": BodyAngularVelocityWrite(bodies)}
    if not rotation_first:
        fields = dict(reversed(fields.items()))
    for device in ("cpu", "cuda:0"):
        sim = SimCfg(device=device, dt=0.01, gravity=(0, 0, 0))
        backend = create_sim_backend("motrixsim", device)(SceneCfg(file=path), sim, 3)
        writes = backend.compile_writes(fields)
        writes.buffer("rotation")[:] = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 2.0, 0.0, 2.0]])
        writes.buffer("omega")[:] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        writes.execute(torch.tensor([2, 0]))
        reads = backend.compile_reads({"q": DofPositionQuery(), "v": DofVelocityQuery()})
        reads.execute()
        velocity = reads["v"].cpu().clone()
        backend.step(10)
        reads.execute()
        results.append((velocity, reads["q"].cpu().clone()))
    for cpu, cuda in zip(*results, strict=True):
        torch.testing.assert_close(cpu, cuda, rtol=1e-5, atol=1e-6)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_rotation_writes_match_native_cpu(tmp_path):
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core.sim.write import KinematicBodyRotationWrite

    path = tmp_path / "rotations.xml"
    path.write_text("""<mujoco><worldbody>
        <body name="base"><freejoint/><geom type="sphere" size=".1"/></body>
        <body name="pivot" pos="1 0 0"><joint type="ball" name="ball"/><geom type="sphere" size=".1"/></body>
        <body name="target" mocap="true" pos="2 0 0"><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>""")
    fields = {
        "base": BodyRotationWrite(("base",)),
        "pivot": JointQuaternionWrite(("ball",)),
        "target": KinematicBodyRotationWrite(("target",)),
    }
    values = torch.tensor(
        [[0, 0, 0, 0], [torch.nan, 0, 0, 1], [torch.inf, 0, 0, 1], [0, 0, 0, 1e-8], [0, 0, 0, 1e-6], [0, 3, 0, 4]]
    )
    snapshots = []
    for device in ("cpu", "cuda:0"):
        results = []
        backend = create_sim_backend("motrixsim", device)(SceneCfg(file=path), SimCfg(device=device), len(values))
        reads = backend.compile_reads({"q": DofPositionQuery(), "target": LinkQuaternionQuery(link="target")})
        seed = backend.compile_writes(fields)
        for name in fields:
            seed.buffer(name)[:] = torch.tensor([0, 0, 3, 4])
        for reset in (False, True):
            seed.execute()
            program = backend.compile_writes(fields, reset=reset)
            for name in fields:
                program.buffer(name)[:, 0] = values
            program.execute()
            reads.execute()
            results.extend((reads["q"].cpu().clone(), reads["target"].cpu().clone()))

        # A finite input can overflow the native float32 squared norm. Compare
        # the written DOFs directly, before interpreting them as a link orientation.
        large = backend.compile_writes({name: fields[name] for name in ("base", "pivot")})
        for name in ("base", "pivot"):
            large.buffer(name)[:] = torch.tensor([0, 3e20, 0, 4e20])
        large.execute()
        reads.execute()
        results.append(reads["q"].cpu().clone())
        snapshots.append(results)

    torch.testing.assert_close(snapshots[1], snapshots[0])


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_write_selection_preserves_unselected_state():
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry

    cfg = registry.make_env_config("cartpole")
    cfg.sim.device = "cuda"
    backend = create_sim_backend("motrixsim", "cuda")(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads({"q": DofPositionQuery()})
    position = reads["q"]
    initial = backend.compile_writes({"q": JointPositionWrite(("slider",))})
    initial.buffer("q").fill_(1)
    initial.execute()
    reads.execute()
    for reset in (False, True):
        program = backend.compile_writes({"q": JointPositionWrite(("slider",))}, reset=reset)
        values = program.buffer("q")
        values[:, 0] = values.new_tensor([4, 5, 6])
        before = position.clone()
        program.execute(torch.empty(0, dtype=torch.long, device=position.device))
        torch.testing.assert_close(position, before)
        program.execute(torch.tensor([2, 0], device=position.device))
        reads.execute()
        expected = [4, 1, 6]
        torch.testing.assert_close(position[:, 0], position.new_tensor(expected))


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_warp_rejects_parameter_writes_at_compilation():
    pytest.importorskip("motrixsim.gpu")
    from motrix_env_core import registry
    from motrix_env_core.sim.write import GeomFrictionWrite, GeomSizeWrite, LinkComWrite, LinkMassWrite

    cfg = registry.make_env_config("cartpole")
    cfg.sim.device = "cuda:0"
    backend = create_sim_backend("motrixsim", cfg.sim.device)(cfg.scene, cfg.sim, 2)
    for write in (
        LinkMassWrite(("cart",)),
        LinkComWrite(("cart",)),
        GeomFrictionWrite(("cpole",)),
        GeomSizeWrite(("cpole",)),
    ):
        with pytest.raises(NotImplementedError, match=type(write).__name__):
            backend.compile_writes({"override": write}, reset=True)
