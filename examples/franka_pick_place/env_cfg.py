# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from pathlib import Path

import torch
from motrix_robots.franka import PANDA_ASSET_DIR, FrankaPanda

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import BodyCfg, KeyPoseCfg, MjcfFileCfg, SceneCfg, SceneObjsCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.observations import FuncObservationCfg, ManagerObservationGroupCfg, ObservationTermCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomCartesianSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector

HERE = Path(__file__).parent
ARM = tuple(f"joint{i}" for i in range(1, 8))
HOME = (-0.34556, 0.1101, 0.0, -2.26081, 0.0, 2.37091, 0.43984)


@configclass(kw_only=True)
class PickPlaceObjects(SceneObjsCfg):
    ball: BodyCfg


def _reset_robot(
    ctx: ManagerContext, env_ids: torch.Tensor, writes: Mapping[str, torch.Tensor], pose: torch.Tensor
) -> None:
    writes["position"].copy_(pose)


def _vector(ctx: ManagerContext, value: torch.Tensor) -> torch.Tensor:
    return value.flatten(1).float()


def _placement(
    ctx: ManagerContext,
    center: torch.Tensor,
    velocity: torch.Tensor,
    ball_size: torch.Tensor,
    target: torch.Tensor,
    divider: torch.Tensor,
    half_extents: torch.Tensor,
) -> torch.Tensor:
    """Measure the sphere against the static axis-aligned divider and tabletop marker."""
    radius = ball_size[0]
    outside = ((center - divider).abs() - half_extents).clamp_min(0)
    gap = torch.linalg.vector_norm(outside, dim=1) - radius
    delta = center - target
    delta[:, 2] -= radius
    error = torch.linalg.vector_norm(delta, dim=1)
    speed = torch.linalg.vector_norm(velocity, dim=1)
    return torch.stack((gap, error, speed), dim=1)


def make_cfg() -> ManagerBasedEnvCfg:
    robot = FrankaPanda(
        model=MjcfFileCfg(file=PANDA_ASSET_DIR / "panda_lift.xml"),
        key_pose=KeyPoseCfg(
            joint_names=[*ARM, "finger_joint1", "finger_joint2"],
            poses={"default": [*HOME, 0.04, 0.04]},
        ),
    )
    ball = BodyCfg(model=MjcfFileCfg(file=HERE / "ball.xml"), base_link_name="ball", translation=(0.5, -0.18, 0.025))
    joints = JointSelector(names=tuple(robot.key_pose.joint_names))
    hand = LinkSelector(names="hand")
    sphere = RootLinkSelector("ball")
    wall = GeomSelector(entity=None, names="divider")
    pads = GeomSelector(names=("left_finger_pad", "right_finger_pad", "hand_capsule"))
    ball_geom = GeomSelector(entity="ball", names="sphere")
    signals = {
        "joints": JointSelector(names=ARM).position,
        "hand": hand.position,
        "hand_quat": hand.quaternion,
        "ball": sphere.position,
        "ball_quat": sphere.quaternion,
        "ball_wall": GeomCartesianSelector(ball_geom, wall).colliding,
        "hand_wall": GeomCartesianSelector(pads, wall).colliding,
    }
    observations: dict[str, ManagerObservationGroupCfg | dict[str, ObservationTermCfg | None] | None] = {
        name: {name: FuncObservationCfg(func=_vector, params={"value": signal})} for name, signal in signals.items()
    }
    observations["placement"] = {
        "measurements": FuncObservationCfg(
            func=_placement,
            params={
                "center": sphere.position,
                "velocity": sphere.linear_velocity,
                "ball_size": ball_geom.default_size,
                "target": GeomSelector(entity=None, names="target").position,
                "divider": wall.position,
                "half_extents": wall.default_size,
            },
        )
    }
    return ManagerBasedEnvCfg(
        scene=SceneCfg(file=HERE / "scene.xml", objs=PickPlaceObjects(robot=robot, ball=ball)),
        sim=SimCfg(dt=0.002),
        ctrl_dt=0.01,
        events={
            "home": FuncEventCfg(
                func=_reset_robot,
                mode="sim_reset",
                params={"writes": {"position": joints.write.position}, "pose": joints.default_position},
            )
        },
        actions={
            "arm": JointPositionActionCfg(
                actuators=ActuatorSelector(names=tuple(f"actuator{i}" for i in range(1, 8))),
                use_default_offset=False,
                action_scale=1.0,
            ),
            "gripper": JointPositionActionCfg(
                actuators=ActuatorSelector(names=("actuator8",)),
                use_default_offset=False,
                action_scale=1.0,
            ),
        },
        observations=observations,
    )
