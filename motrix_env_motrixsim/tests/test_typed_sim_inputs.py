# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Real Manager/MotrixSim coverage for joint queries and live read views."""

import re

import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import ObservationTermCfg, ObsTerm
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.sim.read import JointPositionQuery, JointVelocityQuery
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_envs.locomotion.wbt.g1.common import MOTION_DIR, make_g1_wbt_cfg


def _joint_observation(
    ctx: ManagerContext,
    position: torch.Tensor,
    velocity: torch.Tensor,
) -> torch.Tensor:
    return torch.cat((position, velocity), dim=-1)


def _joint_reward(ctx: ManagerContext, *, position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return (position.square() + velocity.square()).sum(dim=1)


@configclass(kw_only=True)
class _JointObservationCfg(ObservationTermCfg):
    position: JointPositionQuery
    velocity: JointVelocityQuery

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(
            _joint_observation,
            self.position,
            self.velocity,
        )


@pytest.mark.integration
def test_g1_manager_joint_queries_share_live_views_across_lifecycle() -> None:
    """Positional/keyword query terms must read the same ordered, refreshed arena.

    Reuse the real task rather than copying its actions, resets or motion setup.
    One three-lane environment exercises both full and noncontiguous row resets.
    """
    cfg = make_g1_wbt_cfg(motion_files=(str(MOTION_DIR / "dance"),))
    cfg.command_cfgs()["motion"].start_at_timestep_zero_prob = 1.0
    # A deliberately non-model-order subset catches accidental whole-body reads
    # and selectors that silently restore canonical joint order.
    all_names = tuple(cfg.scene.objs.robot.resolve_name(name) for name in cfg.scene.objs.robot.key_pose.joint_names)
    names = (all_names[-1], all_names[0], all_names[len(all_names) // 2])
    selection = JointSelector(entity="robot", names=names)
    position_query = JointPositionQuery(selection=selection)
    velocity_query = JointVelocityQuery(selection=selection)
    equivalent_selection = JointSelector(
        entity="robot", patterns=tuple(re.escape(name) for name in names), preserve_order=True
    )
    equivalent_position = JointPositionQuery(selection=equivalent_selection)
    equivalent_velocity = JointVelocityQuery(selection=equivalent_selection)
    cfg.observations = {
        **cfg.observation_group_cfgs(),
        "typed_joints": {"state": _JointObservationCfg(position=position_query, velocity=velocity_query)},
    }
    cfg.rewards = {
        **cfg.reward_cfgs(),
        "typed_joints": FuncRewardCfg(
            weight=1.0,
            func=_joint_reward,
            params={"position": equivalent_position, "velocity": equivalent_velocity},
        ),
    }
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="motrixsim", headless=True)
    position_key = env._runtime._term_query_keys[position_query]
    velocity_key = env._runtime._term_query_keys[velocity_query]
    position = env._runtime._sim_reads[position_key]
    velocity = env._runtime._sim_reads[velocity_key]
    assert isinstance(position, torch.Tensor)
    assert isinstance(velocity, torch.Tensor)
    assert position.shape == velocity.shape == (3, len(names))
    # Distinct declarations retain diagnostics while sharing the physical read.
    equivalent_position_key = env._runtime._term_query_keys[equivalent_position]
    equivalent_velocity_key = env._runtime._term_query_keys[equivalent_velocity]
    assert position is env._runtime._sim_reads[equivalent_position_key]
    assert velocity is env._runtime._sim_reads[equivalent_velocity_key]
    assert env._runtime._sim_reads.query(position_key) is position_query
    assert env._runtime._sim_reads.query(velocity_key) is velocity_query
    assert env._runtime._sim_reads.query(equivalent_position_key) is equivalent_position
    assert env._runtime._sim_reads.query(equivalent_velocity_key) is equivalent_velocity
    # Direct backend callers use the same selection lowering without a supplied model.
    reference = env.sim.compile_reads({"position": position_query, "velocity": velocity_query})

    def assert_current_views() -> None:
        # Refresh only the independent reference program. A missing Manager
        # lifecycle refresh must not be hidden by refreshing env._runtime._sim_reads here.
        reference.execute()
        assert env._runtime.read_view(position_query) is position
        assert env._runtime.read_view(velocity_query) is velocity
        torch.testing.assert_close(position, reference["position"], rtol=0, atol=0)
        torch.testing.assert_close(velocity, reference["velocity"], rtol=0, atol=0)
        assert bool(torch.isfinite(position).all())
        assert bool(torch.isfinite(velocity).all())

    initial = env.reset()
    assert_current_views()
    torch.testing.assert_close(initial.obs["typed_joints"], torch.cat((position, velocity), dim=1))
    initial_position = position.clone()
    initial_velocity = velocity.clone()

    transition = env.step(torch.full((3, *env.action_space.shape), 0.1))
    assert_current_views()
    torch.testing.assert_close(transition.obs["typed_joints"], torch.cat((position, velocity), dim=1))
    expected_reward = (position.square() + velocity.square()).sum(dim=1) * cfg.ctrl_dt
    torch.testing.assert_close(transition.reward_terms["typed_joints"], expected_reward)
    assert not (torch.equal(position, initial_position) and torch.equal(velocity, initial_velocity))

    before_position = position.clone()
    before_velocity = velocity.clone()
    state = env.reset(torch.tensor([2, 0]))
    assert_current_views()
    torch.testing.assert_close(position[1], before_position[1], rtol=0, atol=0)
    torch.testing.assert_close(velocity[1], before_velocity[1], rtol=0, atol=0)
    assert not (
        torch.equal(position[[2, 0]], before_position[[2, 0]])
        and torch.equal(velocity[[2, 0]], before_velocity[[2, 0]])
    )
    torch.testing.assert_close(state.obs["typed_joints"], torch.cat((position, velocity), dim=1))

    state = env.reset(torch.arange(3))
    assert_current_views()
    torch.testing.assert_close(state.obs["typed_joints"], torch.cat((position, velocity), dim=1))
