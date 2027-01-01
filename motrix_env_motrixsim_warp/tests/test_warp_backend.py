# Copyright Motphys Technology Co., Ltd. 2025, 2027
# SPDX-License-Identifier: Apache-2.0

"""Warp read, write, device and reset contracts."""

from importlib.util import find_spec

import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    BodyAngularVelocityWrite,
    BodyRotationWrite,
    DofPositionQuery,
    DofVelocityQuery,
    GeomLinearVelocityQuery,
    GeomPairCollidingQuery,
    GeomPositionQuery,
    JointPositionQuery,
    JointPositionWrite,
    LinkLinearVelocityQuery,
    LinkNetContactForceQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
    SensorValuesQuery,
    SitePositionQuery,
)
from motrix_env_core.sim.model import DofPositionLimitsQuery, KinematicTreeQuery
from motrix_env_core.sim.registry import get_sim_backend_type
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_core.sim.write import (
    CtrlTargetsWrite,
    JointQuaternionWrite,
    JointVelocityWrite,
    KinematicBodyPositionWrite,
    KinematicBodyRotationWrite,
)

pytestmark = pytest.mark.integration
requires_warp = pytest.mark.skipif(
    not torch.cuda.is_available()
    or find_spec("motrix_env_motrixsim_warp") is None
    or find_spec("motrix_env_motrixsim_warp.register") is None,
    reason="requires the Warp backend and NVIDIA CUDA",
)


@requires_warp
def test_warp_control_snapshots_on_alternating_caller_streams():
    cfg = registry.make_env_config("cartpole")
    device = torch.device("cuda:0")
    with torch.device(device):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads(
        {
            "ctrl": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None)),
            "alias": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None)),
        }
    )
    writes = backend.compile_writes({"ctrl": CtrlTargetsWrite(ActuatorSelector(entity=None))})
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


@requires_warp
def test_warp_control_staging_preserves_unselected_worlds():
    cfg = registry.make_env_config("cartpole")
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads({"ctrl": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None))})
    controls = reads["ctrl"]
    writes = backend.compile_writes({"ctrl": CtrlTargetsWrite(ActuatorSelector(entity=None))})
    initial = controls.clone()
    writes.buffer("ctrl").copy_(initial + 1)
    torch.testing.assert_close(controls, initial)

    writes.execute(torch.tensor([1], device=backend.device))

    reads.execute()
    initial[1] += 1
    torch.testing.assert_close(controls, initial)


@requires_warp
def test_warp_partial_reset_publishes_kinematics_only_for_selected_worlds(tmp_path):
    scene = tmp_path / "falling.xml"
    scene.write_text(
        '<mujoco><worldbody><body name="load" pos="0 0 1"><freejoint/>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    sim = SimCfg(gravity=(0, 0, -9.81), dt=0.01)
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=scene), sim, 2)
    reads = backend.compile_reads({"xyz": LinkPositionQuery(selection=LinkSelector(entity=None, names="load"))})
    initial = reads["xyz"].clone()
    backend.step(5)
    reads.execute()
    falling = reads["xyz"].clone()
    assert (falling[:, 2] < initial[:, 2]).all()

    ids = torch.tensor([1], device="cuda:0")
    backend.compile_writes({}, reset=True).execute(ids)
    # Read both worlds so a stale snapshot cannot hide changes to the untouched world.
    reads.execute()
    torch.testing.assert_close(reads["xyz"][0], falling[0], rtol=0, atol=0)
    torch.testing.assert_close(reads["xyz"][1], initial[1])


@requires_warp
def test_warp_native_sensor_channels_match_cpu_on_selected_worlds(tmp_path):
    pytest.importorskip("motrix_env_motrixsim")
    path = tmp_path / "slider.xml"
    path.write_text("""<mujoco><worldbody><body name="load" pos="0 0 1">
        <joint name="z" type="slide" axis="0 0 1"/><geom type="sphere" size=".1"/>
        <site name="tip" pos="0 0 .1"/></body></worldbody>
        <sensor><jointvel name="speed" joint="z"/>
        <framepos name="point" objtype="site" objname="tip"/></sensor></mujoco>""")
    queries = {"combined": SensorSelector(("speed", "point")).values, "point": SensorSelector("point").values}
    snapshots = []
    for name, device in (("motrixsim", "cpu"), ("motrixsim-warp", "cuda:0")):
        with torch.device(device):
            backend = get_sim_backend_type(name)(SceneCfg(file=path), SimCfg(gravity=(0, 0, -9.81)), 2)
        reads = backend.compile_reads(queries)
        backend.step(1)
        reads.execute()
        first = reads["combined"].clone()
        backend.step(1)
        reads.execute(torch.tensor([1], device=device))
        torch.testing.assert_close(reads["combined"][0], first[0])
        assert reads["combined"][1, 0] < first[1, 0]
        torch.testing.assert_close(reads["combined"][:, 1:], reads["point"])
        snapshots.append(reads["combined"].cpu())
    torch.testing.assert_close(*snapshots)


@requires_warp
def test_warp_rejects_unsupported_contact_and_sensor_reads(tmp_path):
    from motrix_env_core.config import configclass
    from motrix_env_core.config.scene.base import SceneSensorsCfg
    from motrix_env_core.config.scene.sensor import (
        ActuatorForceSensorCfg,
        ContactSensorCfg,
        PinholeCameraCfg,
        RaycastCameraSensorCfg,
    )
    from motrix_env_core.sim.read import RaycastCameraImageQuery

    path = tmp_path / "sensors.xml"
    path.write_text("""<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body name="load"><joint name="z" type="slide"/><geom name="box" type="box" size=".1 .1 .1"/>
        <site name="tip"/></body></worldbody><actuator><motor name="motor" joint="z"/></actuator>
        <sensor><touch name="touch" site="tip"/>
        <contact name="hits" geom1="floor" geom2="box" data="found" num="1"/></sensor></mujoco>""")

    @configclass
    class Sensors(SceneSensorsCfg):
        found: ContactSensorCfg = ContactSensorCfg(geom1="floor", geom2="box")
        force: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="motor")
        camera: RaycastCameraSensorCfg = RaycastCameraSensorCfg(
            site="tip", width=4, height=3, far=10, projection=PinholeCameraCfg(fx=4, fy=4, cx=2, cy=1.5)
        )

    sim = SimCfg()
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=path, sensors=Sensors()), sim, 2)
    queries = {
        "link_force": LinkNetContactForceQuery(selection=LinkSelector(entity=None, names="load")),
        "link_forces": LinkNetContactForceQuery(selection=LinkSelector(entity=None, names=("load",))),
        "touch_value": SensorValuesQuery(selection=SensorSelector(("touch",))),
        "contact_value": SensorValuesQuery(selection=SensorSelector(("hits",))),
        "contact_count": SensorValuesQuery(selection=SensorSelector(("found",))),
        "actuator_force": SensorValuesQuery(selection=SensorSelector(("force",))),
        "camera_values": SensorValuesQuery(selection=SensorSelector(("camera",))),
        "depth_image": RaycastCameraImageQuery(selection=SensorSelector("camera")),
    }
    for key, query in queries.items():
        with pytest.raises(NotImplementedError, match="camera" if key in ("camera_values", "depth_image") else key):
            backend.compile_reads({key: query})
    with pytest.raises(KeyError, match="missing"):
        backend.compile_reads({"unknown": SensorSelector("missing").values})


@requires_warp
@pytest.mark.parametrize("selected", [None, [2, 0]])
def test_warp_reads_and_writes_compose_in_caller_graph(selected):
    cfg = registry.make_env_config("cartpole")
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 3)
    writes = backend.compile_writes({"ctrl": CtrlTargetsWrite(ActuatorSelector(entity=None))})
    reads = backend.compile_reads({"ctrl": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None))})
    value = writes.buffer("ctrl")
    after_full = torch.empty_like(value)
    ids = None if selected is None else torch.tensor(selected, device=backend.device)
    rows = slice(None) if ids is None else ids
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        writes.execute(ids)
        reads.execute(ids)
        after_full.copy_(reads["ctrl"])
        value.add_(2)
        writes.execute(ids)
        reads.execute(ids)
    for index in (0, 2):
        value.fill_(index + 1)
        graph.replay()
        expected = torch.zeros_like(value)
        expected[rows] = index + 1
        torch.testing.assert_close(after_full, expected)
        expected[rows] += 2
        torch.testing.assert_close(reads["ctrl"], expected)


@pytest.mark.parametrize("sim_device", ["cpu", pytest.param("cuda:0", marks=requires_warp)])
def test_model_and_partial_io_contracts(sim_device):
    if sim_device == "cpu":
        pytest.importorskip("motrix_env_motrixsim")
    cfg = registry.make_env_config("acrobot", mode="play")
    device = torch.device(sim_device)
    with torch.device(device):
        backend = get_sim_backend_type("motrixsim" if device.type == "cpu" else "motrixsim-warp")(cfg.scene, cfg.sim, 4)
    joints = ("elbow", "shoulder")
    limits = DofPositionLimitsQuery()
    with torch.device("meta"):
        model = backend.compile_model((limits,))
    for limit in model.query_values[limits].T:
        assert limit.shape == (backend.num_dof_pos,)
        assert limit.dtype == torch.float32
        assert limit.device == device
    with pytest.raises(KeyError, match="unknown"):
        backend.compile_model((KinematicTreeQuery(BodySelector(None, "unknown")),))

    missing_geom = GeomSelector(entity=None, names="missing_geom")
    for query in (
        GeomPositionQuery(selection=missing_geom),
        GeomLinearVelocityQuery(selection=missing_geom),
        SitePositionQuery(selection=SiteSelector(entity=None, names=("missing_site",))),
    ):
        with pytest.raises(KeyError, match="probe.*missing_"):
            backend.compile_reads({"probe": query})

    program = backend.compile_writes(
        {"position": JointPositionWrite(JointSelector(entity=None, names=joints))}, reset=True
    )
    read = backend.compile_reads(
        {
            "position": JointPositionQuery(selection=JointSelector(entity=None, names=joints)),
            "alias": JointPositionQuery(selection=JointSelector(entity=None, names=joints)),
            "shoulder": JointPositionQuery(selection=JointSelector(entity=None, names=("shoulder",))),
            "links": LinkPositionQuery(selection=LinkSelector(entity=None, names=("lower_arm", "upper_arm"))),
        }
    )
    read.execute()
    assert read["position"] is read["alias"]
    assert read["position"].shape == program.buffer("position").shape == (4, 2)
    assert read["position"].dtype == program.buffer("position").dtype == torch.float32
    assert read["links"].shape == (4, 2, 3)
    assert read["links"].dtype == torch.float32
    expected = read["position"].clone()
    links_before = read["links"].clone()
    ids = torch.tensor([3, 0], dtype=torch.int32, device=device)
    compact = torch.tensor([[0.2, -0.1], [-0.4, 0.3]], device=device)
    program.buffer("position")[ids] = compact
    program.execute(ids)
    read.execute(ids)
    expected[ids] = compact
    torch.testing.assert_close(read["position"], expected)
    torch.testing.assert_close(read["shoulder"], expected[:, 1:2])
    torch.testing.assert_close(read["links"][1:3], links_before[1:3])
    assert not torch.equal(read["links"][ids], links_before[ids])

    for bad_ids, error, message in (
        (torch.tensor([[0]]), TypeError, "one-dimensional"),
        (torch.tensor([0.0]), TypeError, "integer"),
    ):
        for execute in (read.execute, program.execute):
            with pytest.raises(error, match=message):
                execute(bad_ids)
    # The native CPU query program validates row bounds itself.
    with pytest.raises(ValueError if device.type == "cpu" else IndexError, match="out of range"):
        read.execute(torch.tensor([4]))
    with pytest.raises(IndexError, match="out of range"):
        program.execute(torch.tensor([4]))
    read.execute(torch.tensor([0, 0]))
    with pytest.raises(ValueError, match="duplicates"):
        program.execute(torch.tensor([0, 0]))
    with pytest.raises(ValueError, match="duplicate"):
        backend.compile_reads(
            {"position": JointPositionQuery(selection=JointSelector(entity=None, names=("elbow", "elbow")))}
        )
    with pytest.raises(ValueError, match="conflict"):
        backend.compile_writes(
            {
                "a": JointPositionWrite(JointSelector(entity=None, names=joints)),
                "b": JointPositionWrite(JointSelector(entity=None, names=("elbow",))),
            }
        )
    with pytest.raises(ValueError, match="empty"):
        backend.compile_writes({"mocap": KinematicBodyPositionWrite(BodySelector(entity=None, names=()))})


@requires_warp
def test_warp_ball_joint_write_normalizes_each_quaternion(tmp_path):
    scene = tmp_path / "ball.xml"
    scene.write_text(
        '<mujoco><worldbody><body name="link"><joint type="ball" name="ball"/>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    device = torch.device("cuda:0")
    with torch.device(device):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=scene), SimCfg(), 2)
    writes = backend.compile_writes({"ball": JointQuaternionWrite(JointSelector(entity=None, names=("ball",)))})
    reads = backend.compile_reads({"position": DofPositionQuery()})
    writes.buffer("ball")[:, 0] = torch.tensor([[0, 3, 0, 4], [0, 0, 0, 2]], device=device)
    writes.execute()
    reads.execute()
    torch.testing.assert_close(reads["position"], torch.tensor([[0, 0.6, 0, 0.8], [0, 0, 0, 1]], device=device))


@requires_warp
@pytest.mark.parametrize("name", ["go2-walk-flat", "go2-walk-rough"])
def test_warp_metadata_and_terrain_follow_simulation_device(name):
    pytest.importorskip("motrix_env_motrixsim")
    cfg = registry.make_env_config(name)
    cpu = get_sim_backend_type("motrixsim")(cfg.scene, cfg.sim, 1)
    device = torch.device("cuda:0")
    with torch.device(device):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 1)
    body = cfg.scene.objs.robot.resolved_base_link_name
    tree = KinematicTreeQuery(BodySelector(None, body))
    assert backend.compile_model((tree,)).query_values[tree].axes.device == device
    ids = torch.tensor([0])
    xy = torch.tensor([[[0.0, 0.0], [0.25, 0.25]]])
    expected = cpu.sample_terrain_height("floor", ids, xy)
    actual = backend.sample_terrain_height("floor", ids, xy)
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


@requires_warp
def test_warp_heightfield_samples_live_transformed_worlds(moving_heightfield_scene):
    pytest.importorskip("motrix_env_motrixsim")
    cpu = get_sim_backend_type("motrixsim")(moving_heightfield_scene, SimCfg(), 3)
    with torch.device("cuda:0"):
        warp_backend = get_sim_backend_type("motrixsim-warp")(moving_heightfield_scene, SimCfg(), 3)
    writes = [
        backend.compile_writes({"lift": JointPositionWrite(JointSelector(entity=None, names=("lift",)))})
        for backend in (cpu, warp_backend)
    ]
    ids = torch.tensor([0, 2])
    xy = torch.tensor([[[11.0, 20], [11, 21], [2, 0]], [[11, 20], [11, 19], [22, 40]]])

    for positions in (torch.zeros(3, 1), torch.tensor([[0.0], [-1.0], [2.0]])):
        for write in writes:
            write.buffer("lift").copy_(positions)
            write.execute()
        expected = cpu.sample_terrain_height("terrain", ids, xy)
        for backend in (cpu, warp_backend):
            actual = backend.sample_terrain_height("terrain", ids.flip(0).to(backend.device), xy.flip(0))
            torch.testing.assert_close(actual.cpu().flip(0), expected, rtol=1e-5, atol=1e-5)
            full_xy = xy.new_zeros((3, *xy.shape[1:]))
            full_xy[ids] = xy
            full = backend.sample_terrain_height("terrain", None, full_xy)
            torch.testing.assert_close(full.cpu()[ids], expected, rtol=1e-5, atol=1e-5)


@requires_warp
def test_warp_keeps_captured_read_inputs_alive():
    cfg = registry.make_env_config("cartpole")
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads(
        {
            "cart_velocity": LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="cart")),
            "dof_velocity": DofVelocityQuery(),
        }
    )
    updates = backend.compile_writes({"slider": JointVelocityWrite(JointSelector(entity=None, names=("slider",)))})
    for speed in (0.5, -0.25, 1.0):
        updates.buffer("slider").fill_(speed)
        updates.execute()
        backend.step(1)
        reads.execute()
        velocity = reads["cart_velocity"]
        assert (velocity[:, 0] * speed > 0).all()
        torch.testing.assert_close(velocity[:, 0], reads["dof_velocity"][:, 0])
        torch.testing.assert_close(velocity[:, 1:], torch.zeros_like(velocity[:, 1:]))


@requires_warp
@pytest.mark.parametrize("rotation_first", [False, True])
def test_warp_world_angular_velocity_follows_native_field_order(tmp_path, rotation_first):
    pytest.importorskip("motrix_env_motrixsim")
    path = tmp_path / "rotors.xml"
    path.write_text("""<mujoco><worldbody>
        <body name="a"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
        <body name="b" pos="1 0 0"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
        </worldbody></mujoco>""")
    results = []
    bodies = ("b", "a")
    fields = {
        "rotation": BodyRotationWrite(BodySelector(entity=None, names=bodies)),
        "omega": BodyAngularVelocityWrite(BodySelector(entity=None, names=bodies)),
    }
    if not rotation_first:
        fields = dict(reversed(fields.items()))
    for backend_name, device in (("motrixsim", "cpu"), ("motrixsim-warp", "cuda:0")):
        sim = SimCfg(dt=0.01, gravity=(0, 0, 0))
        with torch.device(device):
            backend = get_sim_backend_type(backend_name)(SceneCfg(file=path), sim, 3)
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


@pytest.mark.parametrize("backend_name", ["motrixsim", pytest.param("motrixsim-warp", marks=requires_warp)])
def test_reset_preserves_unwritten_mocap_components(tmp_path, backend_name):
    path = tmp_path / "mocap.xml"
    path.write_text("""<mujoco><worldbody>
        <body name="base"><freejoint/><geom type="sphere" size=".1"/></body>
        <body name="target" mocap="true" pos="2 0 0"><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>""")
    factory = get_sim_backend_type(backend_name)
    with torch.device(factory.device_type):
        backend = factory(SceneCfg(file=path), SimCfg(), 3)
    link = LinkSelector(entity=None, names="target")
    read = backend.compile_reads({"p": LinkPositionQuery(selection=link), "q": LinkQuaternionQuery(selection=link)})
    body = BodySelector(entity=None, names="target")
    fields = {"p": KinematicBodyPositionWrite(body), "q": KinematicBodyRotationWrite(body)}
    seed = backend.compile_writes(fields)
    seed.buffer("p")[:] = torch.tensor([3.0, 4.0, 5.0])
    seed.buffer("q")[:] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    seed.execute()
    rows = torch.tensor([2, 0])
    positions = torch.tensor([[3.0, 4.0, 5.0]]).repeat(3, 1)
    rotations = torch.tensor([[0.0, 1.0, 0.0, 0.0]]).repeat(3, 1)

    def check_pose() -> None:
        read.execute()
        torch.testing.assert_close(read["p"].cpu(), positions)
        # Opposite unit quaternions represent the same orientation.
        torch.testing.assert_close((read["q"].cpu() * rotations).sum(-1).abs(), torch.ones(3))

    reset = backend.compile_writes({}, reset=True)
    reset.execute(rows)
    check_pose()
    for key, expected, value in (("q", rotations, [1.0, 0.0, 0.0, 0.0]), ("p", positions, [6.0, 7.0, 8.0])):
        program = backend.compile_writes({key: fields[key]}, reset=True)
        expected[rows] = torch.tensor(value)
        program.buffer(key)[:] = torch.tensor(value)
        program.execute(rows)
        check_pose()
    reset.execute()
    check_pose()


@requires_warp
def test_warp_rotation_writes_match_native_cpu(tmp_path):
    pytest.importorskip("motrix_env_motrixsim")

    path = tmp_path / "rotations.xml"
    path.write_text("""<mujoco><worldbody>
        <body name="base"><freejoint/><geom type="sphere" size=".1"/></body>
        <body name="pivot" pos="1 0 0"><joint type="ball" name="ball"/><geom type="sphere" size=".1"/></body>
        <body name="target" mocap="true" pos="2 0 0"><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>""")
    fields = {
        "base": BodyRotationWrite(BodySelector(entity=None, names=("base",))),
        "pivot": JointQuaternionWrite(JointSelector(entity=None, names=("ball",))),
        "target": KinematicBodyRotationWrite(BodySelector(entity=None, names=("target",))),
    }
    values = torch.tensor(
        [[0, 0, 0, 0], [torch.nan, 0, 0, 1], [torch.inf, 0, 0, 1], [0, 0, 0, 1e-8], [0, 0, 0, 1e-6], [0, 3, 0, 4]]
    )
    snapshots = []
    for backend_name, device in (("motrixsim", "cpu"), ("motrixsim-warp", "cuda:0")):
        results = []
        with torch.device(device):
            backend = get_sim_backend_type(backend_name)(SceneCfg(file=path), SimCfg(), len(values))
        reads = backend.compile_reads(
            {
                "q": DofPositionQuery(),
                "target": LinkQuaternionQuery(selection=LinkSelector(entity=None, names="target")),
            }
        )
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

        seed.execute()
        reads.execute()
        previous = reads["target"].clone()
        program.execute(torch.tensor([5, 0]))
        reads.execute()
        torch.testing.assert_close(reads["target"][1:5], previous[1:5])
        results.append(reads["target"].cpu().clone())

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


@requires_warp
def test_warp_write_selection_preserves_unselected_state():
    cfg = registry.make_env_config("cartpole")
    with torch.device("cuda"):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 3)
    reads = backend.compile_reads({"q": DofPositionQuery()})
    position = reads["q"]
    initial = backend.compile_writes({"q": JointPositionWrite(JointSelector(entity=None, names=("slider",)))})
    initial.buffer("q").fill_(1)
    initial.execute()
    reads.execute()
    for reset in (False, True):
        program = backend.compile_writes(
            {"q": JointPositionWrite(JointSelector(entity=None, names=("slider",)))}, reset=reset
        )
        values = program.buffer("q")
        values[:, 0] = values.new_tensor([4, 5, 6])
        before = position.clone()
        program.execute(torch.empty(0, dtype=torch.long, device=position.device))
        torch.testing.assert_close(position, before)
        program.execute(torch.tensor([2, 0], device=position.device))
        reads.execute()
        expected = [4, 1, 6]
        torch.testing.assert_close(position[:, 0], position.new_tensor(expected))


@requires_warp
def test_warp_rejects_parameter_writes_at_compilation():
    from motrix_env_core.sim.write import LinkComWrite, LinkMassWrite

    cfg = registry.make_env_config("cartpole")
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 2)
    for write in (
        LinkMassWrite(LinkSelector(entity=None, names=("cart",))),
        LinkComWrite(LinkSelector(entity=None, names=("cart",))),
    ):
        with pytest.raises(NotImplementedError, match=type(write).__name__):
            backend.compile_writes({"override": write}, reset=True)


@requires_warp
def test_warp_rejects_current_pose_collision_reads(tmp_path):
    path = tmp_path / "contacts.xml"
    path.write_text("""<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body name="ball" pos="0 0 .5"><joint name="z" type="slide" axis="0 0 1"/>
        <geom name="sphere" type="sphere" size=".1"/></body></worldbody></mujoco>""")
    sim = SimCfg()
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=path), sim, 2)
    pairs = (("floor", "sphere"),)
    with pytest.raises(NotImplementedError, match="written pose"):
        backend.compile_reads({"hit": GeomPairCollidingQuery(selection=GeomPairSelector(pairs))})
