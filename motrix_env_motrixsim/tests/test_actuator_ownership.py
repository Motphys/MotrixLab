# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Attachment ownership is independent of actuator transmission targets."""

from pathlib import Path

import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene.actuator import MotorActuatorCfg, RefActuatorCfg
from motrix_env_core.config.scene.base import BodyCfg, SceneCfg, SceneObjsCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.control import ActuatorControlManager
from motrix_env_core.sim.model import ActuatorJointPositionQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector

mtx = pytest.importorskip("motrixsim")

from motrix_env_motrixsim.runtime import MotrixSimBackend  # noqa: E402
from motrix_env_motrixsim_common.model import build_scene_entity_map  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "transmissions.xml"
    # A tendon and a joint may share a name; ownership must not depend on either.
    path.write_text("""<mujoco><worldbody><body name="base">
      <joint name="hinge"/><geom type="sphere" size="0.1" mass="1"/>
      <body name="tip"><joint name="elbow"/>
        <geom type="sphere" size="0.1" mass="1"/></body>
      </body></worldbody><tendon><fixed name="hinge">
        <joint joint="hinge" coef="1"/></fixed></tendon><actuator>
      <motor name="tendon_drive" tendon="hinge"/>
      <motor name="joint_drive" joint="hinge"/>
      </actuator></mujoco>""")
    return path


def attached_scene(source: Path) -> SceneCfg:
    @configclass
    class Objects(SceneObjsCfg):
        first: BodyCfg = BodyCfg(model=MjcfFileCfg(file=source), base_link_name="base", prefix="left_", suffix="_a")
        second: BodyCfg = BodyCfg(model=MjcfFileCfg(file=source), base_link_name="base", prefix="right_", suffix="_b")

    return SceneCfg(objs=Objects())


@pytest.mark.parametrize("mode", ["import", "wrapper", "append", "replace", "remove"])
def test_final_actuator_collection_is_owned_in_native_order(source: Path, mode: str) -> None:
    scene = attached_scene(source)
    cfgs = {
        "import": None,
        "wrapper": {"tendons": RefActuatorCfg(names=("tendon_drive",))},
        "append": {"tendons": RefActuatorCfg(names=("tendon_drive",)), "added": MotorActuatorCfg(joint_name="elbow")},
        "replace": {"added": MotorActuatorCfg(joint_name="elbow")},
        "remove": {},
    }
    scene.objs.first.actuators = cfgs[mode]
    backend = MotrixSimBackend(scene, SimCfg(), 2)
    entity_map = backend.entity_map
    local = ("tendon_drive", "joint_drive") if mode in ("import", "wrapper", "append") else ()
    if mode in ("append", "replace"):
        local += ("added",)
    assert entity_map.entities["first"].actuators == {name: f"left_{name}_a" for name in local}
    assert entity_map.entities["second"].actuators == {
        "tendon_drive": "right_tendon_drive_b",
        "joint_drive": "right_joint_drive_b",
    }
    for entity in ("first", "second"):
        owned = tuple(entity_map.entities[entity].actuators.values())
        assert owned == tuple(name for name in entity_map.actuator_names if name in owned)
    expected_joint_targets = {"right_joint_drive_b": "right_hinge_b"}
    if mode in ("import", "wrapper", "append"):
        expected_joint_targets["left_joint_drive_a"] = "left_hinge_a"
    if mode in ("append", "replace"):
        expected_joint_targets["left_added_a"] = "left_elbow_a"
    assert entity_map.actuator_joint_targets == expected_joint_targets
    tendon = ActuatorSelector("second", names=("tendon_drive",))
    assert tendon.resolve(entity_map) == ("right_tendon_drive_b",)
    assert ActuatorSelector("second", patterns=(".*_drive",)).resolve(entity_map) == (
        "right_tendon_drive_b",
        "right_joint_drive_b",
    )
    with pytest.raises(ValueError, match="right_tendon_drive_b.*must target a single-DOF joint"):
        backend.compile_model([ActuatorJointPositionQuery(selection=tendon)])


def test_native_scene_mapping_uses_explicit_attachment_provenance(source: Path) -> None:
    scene = SceneCfg(objs=SceneObjsCfg(robot=BodyCfg(model=MjcfFileCfg(file=source), base_link_name="base")))
    native = mtx.msd.from_file(str(source)).build()
    entity_map = build_scene_entity_map(
        native,
        scene,
        {"robot": {"tendon_drive": "tendon_drive", "joint_drive": "joint_drive"}},
    )
    assert ActuatorSelector("robot").resolve(entity_map) == ("tendon_drive", "joint_drive")
    assert entity_map.actuator_joint_targets == {"joint_drive": "hinge"}


def test_manager_delays_owned_tendon_controls_without_joint_inference(source: Path) -> None:
    scene = attached_scene(source)
    scene.objs.first.actuators = {
        "imported": RefActuatorCfg(delay_min_lag=1, delay_max_lag=1),
        "added": MotorActuatorCfg(joint_name="elbow"),
    }
    backend = MotrixSimBackend(scene, SimCfg(), 2)
    manager = ActuatorControlManager(backend, scene, 2, compile=False)
    backend.compile_writes({}, reset=True).execute()
    manager.reset()
    selection = ActuatorSelector("first", names=("tendon_drive", "added", "joint_drive"))
    program = manager.bind_prephysics_writes({"targets": selection.write.ctrl})
    program.buffer("targets").copy_(torch.tensor([[3.0, 5.0, 7.0], [11.0, 13.0, 17.0]]))
    reads = backend.compile_reads({"controls": selection.ctrl, "other": ActuatorSelector("second").ctrl})
    program.execute()
    reads.execute()
    # Requests are staged until advance, including the zero-lag new actuator.
    torch.testing.assert_close(reads["controls"], torch.zeros(2, 3))
    manager.advance()
    reads.execute()
    torch.testing.assert_close(reads["controls"], torch.tensor([[0.0, 5.0, 0.0], [0.0, 13.0, 0.0]]))
    manager.advance()
    reads.execute()
    torch.testing.assert_close(reads["controls"], program.buffer("targets"))
    torch.testing.assert_close(reads["other"], torch.zeros(2, 2))
