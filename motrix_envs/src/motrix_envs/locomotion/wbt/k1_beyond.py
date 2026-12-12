# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Booster K1 BeyondMimic preset using the native WBT managers."""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import torch
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    JointCfg,
    KeyPoseCfg,
    MjcfFileCfg,
    PositionActuatorCfg,
    RobotCfg,
    UrdfFileCfg,
    UrdfGeomCfg,
)
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.observations import ObsTerm
from motrix_env_core.manager.rewards import RewardTerm, RewardTermCfg
from motrix_env_core.math.quaternion import rotation_distance
from motrix_env_core.mdp.action import (
    JointPositionActionCfg,
    JointPositionActionState,
    JointPositionActionTerm,
)
from motrix_env_core.mdp.action_space import asymmetric_residual_action_space
from motrix_env_core.sim.read import (
    BodyLinkNetContactForceQuery,
    JointPositionQuery,
    JointVelocityQuery,
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
)
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    BodyAngularVelocityWrite,
    BodyLinearVelocityWrite,
    GeomContactResponseWrite,
    GeomFrictionWrite,
    LinkComWrite,
)

from motrix_env_core import registry
from motrix_envs.config.scene import StandardSceneCfg, StandardSceneObjsCfg
from motrix_envs.locomotion.wbt.cfg import (
    ActionsCfg,
    CommandsCfg,
    ObservationsCfg,
    RewardsCfg,
    WbtEnvCfg,
)
from motrix_envs.locomotion.wbt.k1_actuators import motor_parameters
from motrix_envs.locomotion.wbt.mdp.command import WbtMotionCommandCfg
from motrix_envs.locomotion.wbt.mdp.observations import DofPosRelObsCfg
from motrix_envs.locomotion.wbt.mdp.rewards import EeBodyPosRewardCfg

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
HANDS = ("left_elbow_yaw_link", "right_elbow_yaw_link")
TRACKED = (
    "trunk",
    "aahead_pitch_link",
    "left_hip_roll_link",
    "left_knee_pitch_link",
    FEET[0],
    "right_hip_roll_link",
    "right_knee_pitch_link",
    FEET[1],
    "left_shoulder_roll_link",
    "left_elbow_pitch_link",
    HANDS[0],
    "right_shoulder_roll_link",
    "right_elbow_pitch_link",
    HANDS[1],
)


class PositionServoAction(JointPositionActionTerm):
    def __init__(self, space, state, bias):
        super().__init__(space, state)
        self.bias = bias
        self.penalties = bias.new_zeros((bias.shape[0], 3))

    def _process(self, actions):
        return (
            self.state.default_angles + self.bias + self.state.action_scales * actions
        )


@configclass
class PositionServoActionCfg(JointPositionActionCfg):
    def __call__(self, ctx, actuators):
        names = ctx.cfg.commands.motion.joint_names
        _, kp, _, torque = torch.tensor([motor_parameters(name) for name in names]).T
        lo, hi = ctx.model.others["robot_joint_position_limits"]
        mid = (lo + hi) / 2
        half = (hi - lo) / 2
        # Reset terms read these bounds. The reward uses the hard bounds and applies 0.9 once.
        state = JointPositionActionState(
            action_queue=torch.zeros(ctx.num_envs, 2, len(names)),
            action_ptr=torch.zeros(1, dtype=torch.long),
            default_angles=torch.tensor(
                ctx.cfg.scene.objs.robot.key_pose.poses["default"]
            ),
            action_scales=0.25 * torque / kp,
            joint_lower=mid - 0.9 * half,
            joint_upper=mid + 0.9 * half,
            delay_steps=torch.zeros(ctx.num_envs, dtype=torch.long),
            delay_lo=0,
            delay_hi=0,
        )
        bias = torch.zeros(ctx.num_envs, len(names))
        if not ctx.cfg.playback:
            generator = torch.Generator(device=bias.device).manual_seed(ctx.seed + 127)
            bias.uniform_(-0.02, 0.02, generator=generator)
        # FastSAC maps its tanh output into this finite residual range.
        space = asymmetric_residual_action_space(
            torch.stack((lo, hi)).cpu(),
            state.default_angles.cpu(),
            state.action_scales.cpu(),
        )
        return PositionServoAction(space, state, bias)


@configclass
class MotorJointObsCfg(DofPosRelObsCfg):
    def __call__(self, ctx):
        motor = ctx.actions["joint_position"]

        def observe(runtime: ManagerContext) -> torch.Tensor:
            return (
                runtime.sim["robot_dof_pos"] - motor.state.default_angles - motor.bias
            )

        return ObsTerm(observe)


@configclass
class MotorCostCfg(RewardTermCfg):
    index: int

    def __call__(self, ctx):
        motor = ctx.actions["joint_position"]
        index = self.index

        def cost(runtime: ManagerContext) -> torch.Tensor:
            return motor.penalties[:, index]

        return RewardTerm(cost)


def foot_orientation(ctx: ManagerContext, feet: tuple[int, ...]) -> torch.Tensor:
    motion = ctx.commands["motion"]
    angle = rotation_distance(
        motion.target_body_orientation_relative[:, feet],
        ctx.sim["tracked_body_quat"][:, feet],
    )
    return torch.exp(-angle.square().mean(-1) / 0.2**2)


@configclass
class FootOrientationCfg(RewardTermCfg):
    def __call__(self, ctx):
        return RewardTerm(foot_orientation, tuple(TRACKED.index(name) for name in FEET))


@configclass
class BeyondMimicRewardsCfg(RewardsCfg):
    foot_position: EeBodyPosRewardCfg = EeBodyPosRewardCfg(
        weight=1.5, sigma=0.2, body_names=FEET
    )
    foot_orientation: FootOrientationCfg = FootOrientationCfg(weight=1.5)
    joint_acceleration: MotorCostCfg = MotorCostCfg(weight=-2.5e-6, index=0)
    joint_torque: MotorCostCfg = MotorCostCfg(weight=-1e-5, index=1)
    undesired_contacts: MotorCostCfg = MotorCostCfg(weight=-0.3, index=2)


@configclass
class BeyondMimicObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        dof_pos: MotorJointObsCfg = MotorJointObsCfg(
            noise=ObservationsCfg.PolicyCfg().dof_pos.noise
        )

    @configclass
    class ValueCfg(ObservationsCfg.ValueCfg):
        dof_pos: MotorJointObsCfg = MotorJointObsCfg()

    policy: PolicyCfg = PolicyCfg()
    value: ValueCfg = ValueCfg()


@registry.envcfg("k1-wbt-beyondmimic-position")
@configclass
class K1BeyondMimicPositionCfg(WbtEnvCfg):
    playback: bool = False
    commands: CommandsCfg = CommandsCfg(motion=WbtMotionCommandCfg())
    actions: ActionsCfg = ActionsCfg(joint_position=PositionServoActionCfg())
    observations: BeyondMimicObservationsCfg = BeyondMimicObservationsCfg()
    rewards: BeyondMimicRewardsCfg = BeyondMimicRewardsCfg()

    def build_robot(self, directory: Path) -> RobotCfg:
        model = directory / "robot.xml"
        drives = ET.parse(model).findall("./actuator/position")
        if not drives:
            raise ValueError(f"{model}: expected position actuators")
        joints = [drive.attrib["joint"] for drive in drives]
        return self.robot_with_pose(MjcfFileCfg(file=model), joints)

    @staticmethod
    def robot_with_pose(model, joints, actuators=None) -> RobotCfg:
        defaults = {"left_shoulder_roll_joint": -1.3, "right_shoulder_roll_joint": 1.3}
        return RobotCfg(
            model=model,
            actuators=actuators,
            base_link_name="trunk",
            translation=(0.0, 0.0, 0.57),
            key_pose=KeyPoseCfg(
                joint_names=joints,
                poses={"default": [defaults.get(name, 0.0) for name in joints]},
            ),
        )

    def collision_data(self):
        world = ET.parse(self.scene.objs.robot.model.file).find("worldbody")
        trunk = world.find("./body[@name='trunk']")
        names = tuple(
            g.attrib["name"]
            for g in trunk.findall(".//geom")
            if g.get("name", "").startswith("k1_collision_")
        )
        com = tuple(map(float, trunk.find("inertial").attrib["pos"].split()))
        return names, com

    def __post_init__(self):
        directory = Path(os.environ.get("MOTRIX_K1_BEYOND_DATA", "data/k1-beyondmimic"))
        self.scene = StandardSceneCfg(
            objs=StandardSceneObjsCfg(robot=self.build_robot(directory))
        )
        self.commands.motion.motion_files = tuple(
            str(p) for p in sorted((directory / "motions").glob("*.npz"))
        )
        if not self.commands.motion.motion_files:
            raise ValueError(f"No prepared K1 motions under {directory / 'motions'}")
        self.commands.motion.reference_body_name = "trunk"
        super().__post_init__()
        self._set_tracked_body_names(TRACKED)
        self.queries.model.pop("actuator_kp")
        self.commands.motion.kernel_size = 3
        self.rewards.motion_global_ref_position_error_exp.weight = 0.5
        self.rewards.motion_relative_body_position_error_exp.weight = 1.5
        self.rewards.action_rate_l2.weight = -0.1
        self.rewards.limits_dof_pos.soft_limit = 1.0
        self.rewards.limits_dof_pos.cap = float("inf")
        self.terminations.bad_ref_z.threshold = 0.25
        self.terminations.bad_body_z.body_names = (*FEET, *HANDS)

    def for_play(self):
        cfg = super().for_play()
        cfg.playback = True
        cfg.observations.policy.enable_corruption = False
        return cfg


@registry.envcfg("k1-wbt-beyondmimic-urdf")
@configclass
class K1BeyondMimicUrdfCfg(K1BeyondMimicPositionCfg):
    # Match the original MotrixLab K1 WBT's solref.
    contact_response: tuple[float, float] = (0.010, 1.0)

    def build_robot(self, directory: Path) -> RobotCfg:
        file = directory / "robot.urdf"
        root = ET.parse(file).getroot()
        # The validated MJCF and motion clips use this canonical articulated order.
        joints = [
            joint.attrib["name"]
            for joint in root.findall("joint")
            if joint.get("type") == "revolute"
        ]
        actuators = {}
        joint_cfgs = []
        for name in joints:
            inertia, kp, kd, torque = motor_parameters(name)
            joint_cfgs.append(JointCfg(joint_name=name, armature=inertia))
            actuators[name] = PositionActuatorCfg(
                joint_name=name,
                kp=kp,
                kv=kd,
                inherit_joint_range=True,
                force_range=(-torque, torque),
            )
        geom_cfgs = [
            UrdfGeomCfg(geom_name=g.attrib["name"], priority=2)
            for g in root.findall("link/collision")
        ]
        return self.robot_with_pose(
            UrdfFileCfg(file=file, joints=joint_cfgs, geoms=geom_cfgs),
            joints,
            actuators,
        )

    def collision_data(self):
        model = self.scene.objs.robot.model
        root = ET.parse(model.file)
        origin = root.find("./link[@name='trunk']/inertial/origin")
        com = tuple(map(float, origin.attrib["xyz"].split()))
        return tuple(g.geom_name for g in model.geoms), com


@registry.env("k1-wbt-beyondmimic-urdf")
@registry.env("k1-wbt-beyondmimic-position")
class K1BeyondMimicEnv(ManagerEnv):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.motor = self.action_terms["joint_position"]
        joints = cfg.commands.motion.joint_names
        root = cfg.scene.objs.robot.resolved_base_link_name
        device = self.motor.state.default_angles.device
        self._kp, self._kd, self._torque = torch.tensor(
            [motor_parameters(name)[1:4] for name in joints], device=device
        ).T.unbind(0)
        n, j = self.motor.bias.shape
        self._gains = self.motor.bias.new_ones((n, 2, j))
        self._contact_cursor = 0
        self._substep_error = torch.zeros_like(self.engine_error_codes)
        self._push_time = self._random.uniform((n,), device=device) * 3 + 1

        geoms, com = cfg.collision_data()
        self._contact_response = None
        if isinstance(cfg, K1BeyondMimicUrdfCfg):
            self._contact_response = self.sim.compile_writes(
                {"response": GeomContactResponseWrite(geoms)}, forward_kinematics=False
            )
            buffer = self._contact_response.buffer("response")
            buffer.copy_(buffer.new_tensor(cfg.contact_response))

        self._substep_reads = self.sim.compile_reads(
            {
                "q": JointPositionQuery(joints=joints),
                "qd": JointVelocityQuery(joints=joints),
                "contact": BodyLinkNetContactForceQuery(
                    body=root, exclude_links=(*FEET, *HANDS)
                ),
            }
        )
        contact = self._substep_reads["contact"]
        self._contacts = contact.new_zeros((n, 3, contact.shape[-2]))
        self._position_ctrl_limits = torch.tensor(
            [actuator.ctrl_range for actuator in self.model.actuators], device=device
        )
        if not cfg.playback:
            bodies = (root,)
            dr_writes = {
                "com": LinkComWrite(bodies),
                "friction": GeomFrictionWrite(geoms),
            }
            dr_writes.update(
                kp=ActuatorKpWrite(joints), kd=ActuatorDampingWrite(joints)
            )
            self._dr_write = self.sim.compile_writes(
                dr_writes, forward_kinematics=False
            )

            com_buffer = self._dr_write.buffer("com")
            com_buffer.copy_(
                self.motor.bias.new_tensor(com)
                + self._random.uniform_like(com_buffer) * 0.1
                - 0.05
            )
            friction = self._dr_write.buffer("friction")
            # MotrixSim exposes one sliding coefficient per geom, so use the dynamic band.
            buckets = self._random.uniform((64,), device=device) * 0.7 + 0.3
            ids = torch.randint(64, friction.shape[:-1], device=device)
            friction.copy_(friction.new_tensor((1.0, 0.005, 0.0001)))
            friction[..., 0] = buckets[ids]
            self._push_reads = self.sim.compile_reads(
                {
                    "v": LinkLinearVelocityQuery(link=root),
                    "w": LinkAngularVelocityQuery(link=root),
                }
            )
            self._push_writes = self.sim.compile_writes(
                {
                    "v": BodyLinearVelocityWrite(bodies=bodies),
                    "w": BodyAngularVelocityWrite(bodies=bodies),
                }
            )

    def _reset_sim_rows(self, env_ids, episode_reset):
        super()._reset_sim_rows(env_ids, episode_reset)
        if self._contact_response is not None:
            self._contact_response.execute(env_ids)
        self._contacts[env_ids] = 0
        self.motor.penalties[env_ids] = 0
        if not self.cfg.playback:
            self._gains[env_ids] = (
                self._random.uniform(
                    (env_ids.numel(), 2, self.motor.bias.shape[1]),
                    device=env_ids.device,
                )
                * 0.2
                + 0.9
            )
            self._dr_write.buffer("kp")[env_ids] = self._gains[env_ids, 0] * self._kp
            self._dr_write.buffer("kd")[env_ids] = self._gains[env_ids, 1] * self._kd
            self._dr_write.execute(env_ids)

    def _push_if_due(self):
        self._push_time.sub_(self.cfg.ctrl_dt)
        ids = (self._push_time <= 0).nonzero().flatten()
        if ids.numel() == 0:
            return
        self._push_time[ids] = (
            self._random.uniform((ids.numel(),), device=ids.device) * 3 + 1
        )
        self._push_reads.execute(ids)
        for key, limits in (("v", (0.5, 0.5, 0.2)), ("w", (0.52, 0.52, 0.78))):
            value = self._push_writes.buffer(key)
            current = self._push_reads[key][ids].reshape(ids.numel(), 3)
            delta = (self._random.uniform_like(current) * 2 - 1) * value.new_tensor(
                limits
            )
            value[ids] = (current + delta).reshape_as(value[ids])
        self._push_writes.execute(ids)

    def physics_step(self):
        if not self.cfg.playback:
            self._push_if_due()
        reads = self._substep_reads
        reads.execute()
        kp, kd = self._gains.unbind(1)
        self._prephysics_writes.execute()
        limits = self._position_ctrl_limits
        target = self._action_buffers["joint_position"].clamp(
            limits[:, 0], limits[:, 1]
        )
        last_qd = reads["qd"].clone()
        self.engine_error_codes.zero_()
        for _ in range(self.cfg.sim_substeps):
            last_qd.copy_(reads["qd"])
            # Only used for the reward; MotrixSim applies the position servo.
            effort = (
                kp * self._kp * (target - reads["q"]) - kd * self._kd * last_qd
            ).clamp(-self._torque, self._torque)
            self.sim.step(1, result=self._substep_error)
            self.engine_error_codes.copy_(
                torch.where(
                    self.engine_error_codes == 0,
                    self._substep_error,
                    self.engine_error_codes,
                )
            )
            reads.execute()
            self._contacts[:, self._contact_cursor] = reads["contact"].norm(dim=-1)
            self._contact_cursor = (self._contact_cursor + 1) % self._contacts.shape[1]
        acc, torque, contact = self.motor.penalties.unbind(-1)
        acc.copy_(((reads["qd"] - last_qd) / self.cfg.sim.dt).square().sum(-1))
        torque.copy_(effort.square().sum(-1))
        contact.copy_((self._contacts.amax(1) > 1.0).sum(-1))
