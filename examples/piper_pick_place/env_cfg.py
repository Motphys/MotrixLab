# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from pathlib import Path

import torch
from motrix_robots.piper import ARM_JOINTS, PiperArm

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    BodyCfg,
    KeyPoseCfg,
    LightCfg,
    MjcfFileCfg,
    SceneCfg,
    SceneObjsCfg,
    SceneVisualCfg,
    SystemCameraCfg,
)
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
FINGERS = ("joint7", "joint8")
OPEN = 0.034
TOOL_Z = 0.121
HOME = (-0.422246, 1.70, -1.55, 0.0, 1.13, 0.0)


@configclass(kw_only=True)
class PickPlaceObjects(SceneObjsCfg):
    ball: BodyCfg
    key: LightCfg = LightCfg(direction=(-0.6, 0.55, -1), color=(1.0, 0.94, 0.86), illuminance=4900)
    fill: LightCfg = LightCfg(
        direction=(0.7, -0.5, -0.6), color=(0.56, 0.78, 1.0), illuminance=1650, cast_shadows=False
    )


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
    robot = PiperArm(
        translation=(0, 0, -0.17),  # Align the workbench mount with the tabletop.
        key_pose=KeyPoseCfg(
            joint_names=[*ARM_JOINTS, *FINGERS],
            poses={"default": [*HOME, OPEN, -OPEN]},
        ),
    )
    ball = BodyCfg(model=MjcfFileCfg(file=HERE / "ball.xml"), base_link_name="ball", translation=(0.345, -0.155, 0.025))
    joints = JointSelector(names=tuple(robot.key_pose.joint_names))
    hand = LinkSelector(names="link6")
    sphere = RootLinkSelector("ball")
    wall = GeomSelector(entity=None, names="divider")
    gripper = GeomSelector(names=("link6_geom", "gripper_base_geom", "link7_geom", "link8_geom"))
    ball_geom = GeomSelector(entity="ball", names="sphere")
    signals = {
        "joints": JointSelector(names=ARM_JOINTS).position,
        "hand": hand.position,
        "hand_quat": hand.quaternion,
        "ball": sphere.position,
        "ball_quat": sphere.quaternion,
        "ball_wall": GeomCartesianSelector(ball_geom, wall).colliding,
        "hand_wall": GeomCartesianSelector(gripper, wall).colliding,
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
        scene=SceneCfg(
            file=HERE / "scene.xml",
            objs=PickPlaceObjects(robot=robot, ball=ball),
            visual=SceneVisualCfg(
                ambient_light_brightness=430,
                head_light_luminous_power=180,
                ambient_light_color=(0.45, 0.56, 0.75),
                tone_mapping="aces",
            ),
            system_camera=SystemCameraCfg(lookat=(0.245, 0, 0.09), distance=1.14, elevation=-32, azimuth=160),
        ),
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
                actuators=ActuatorSelector(names=ARM_JOINTS),
                use_default_offset=False,
                action_scale=1.0,
            ),
            "gripper": JointPositionActionCfg(
                actuators=ActuatorSelector(names=FINGERS),
                use_default_offset=False,
                action_scale=1.0,
            ),
        },
        observations=observations,
    )
