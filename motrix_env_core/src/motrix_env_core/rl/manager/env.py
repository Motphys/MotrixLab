# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import field
from types import MappingProxyType
from typing import Any, TypeVar

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg, _ManagerFrontend
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.rl.env import ArrayEnvState, ArrayRLEnv, EpisodeCfg
from motrix_env_core.rl.manager.metrics import FuncMetricCfg, MetricTermCfg
from motrix_env_core.rl.manager.rewards import FuncRewardCfg, ManagerRewardsCfg, RewardTermCfg
from motrix_env_core.rl.manager.runtime import RLManagerRuntime
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg, ManagerTerminationsCfg, TerminationTermCfg
from motrix_env_core.sim import SimDataQuery
from motrix_env_core.sim.backend import RecordConfig, RenderConfig


@configclass
class ManagerBasedRLEnvCfg(ManagerBasedEnvCfg, EpisodeCfg):
    """Add episode outputs to a task. Configure a time_out term to enforce the episode limit."""

    rewards: dict[str, RewardTermCfg | None] = field(default_factory=dict)
    metrics: dict[str, MetricTermCfg | None] = field(default_factory=dict)
    terminations: dict[str, TerminationTermCfg | None] = field(default_factory=dict)

    def reward_cfgs(self) -> dict[str, RewardTermCfg]:
        return manager_group_to_dict(self.rewards, ManagerRewardsCfg, RewardTermCfg, label="reward")

    def metric_cfgs(self) -> dict[str, MetricTermCfg]:
        return manager_group_to_dict(self.metrics, None, MetricTermCfg, label="metric")

    def termination_cfgs(self) -> dict[str, TerminationTermCfg]:
        return manager_group_to_dict(
            self.terminations,
            ManagerTerminationsCfg,
            TerminationTermCfg,
            label="termination",
        )

    def functional_parameters(self) -> Iterator[dict[str, Any]]:
        yield from super().functional_parameters()
        for group in (self.reward_cfgs(), self.metric_cfgs(), self.termination_cfgs()):
            for term in group.values():
                if isinstance(term, (FuncRewardCfg, FuncMetricCfg, FuncTerminationCfg)):
                    yield bind_functional_params(term.func, term.params)

    def validate_for_control(self) -> None:
        """A training recipe can also drive a controller after its episode terms are removed."""
        super().validate_for_control()
        for group, terms in (
            ("rewards", self.reward_cfgs()),
            ("terminations", self.termination_cfgs()),
            ("metrics", self.metric_cfgs()),
        ):
            if terms:
                raise ValueError(f"{group}.{next(iter(terms))} requires ManagerBasedRLEnv")


EnvCfgType = TypeVar("EnvCfgType", bound=ManagerBasedRLEnvCfg)


class ManagerBasedRLEnv(_ManagerFrontend, ArrayRLEnv[EnvCfgType]):
    """Torch-frontend environment whose kernels are built from manager config."""

    _runtime: RLManagerRuntime

    # -- Construction and dependency binding ----------

    def __init__(
        self,
        cfg: EnvCfgType,
        num_envs: int = 1,
        backend: str | None = None,
        seed: int | None = None,
        *,
        headless: bool = False,
        record: RecordConfig | None = None,
    ) -> None:
        """Construct a manager environment using the selected simulator backend.

        The numerical manager kernels run on the generic Torch executor
        (:class:`motrix_env_core.rl.manager.executor.TorchRLManagerExecutor`).
        """
        if not isinstance(cfg, ManagerBasedRLEnvCfg):
            raise TypeError(f"{type(cfg).__name__} must inherit ManagerBasedRLEnvCfg.")
        super().__init__(cfg, num_envs)

        self._runtime = RLManagerRuntime(
            cfg,
            num_envs,
            backend,
            seed,
            render=RenderConfig(headless, record),
            perf=self.perf,
            common_steps=self.common_steps,
            sim_failed=self.engine_error_mask,
            episode_steps=self._episode_steps,
            truncated=self._truncated,
            build_extension=self._build_extension,
        )

    def _build_extension(self, ctx: BuildContext) -> tuple[SimDataQuery, ...]:
        """Build subclass-owned terms and declare extra reads before simulator binding."""
        return ()

    # -- Public state and metadata ----------

    @property
    def state(self) -> ArrayEnvState:
        """Project the public state over the manager-owned runtime tensors."""
        if not self._runtime._observations_ready:
            raise RuntimeError("Manager state is available after reset() prepares observations.")
        return ArrayEnvState(
            obs=self._runtime._observation_manager.observation,
            reward=self._runtime._reward_manager.total_reward,
            terminated=self._runtime._termination_manager.terminated,
            truncated=self._truncated,
            episode_steps=self._episode_steps,
            reward_terms=self._runtime._reward_manager.reward_terms,
            metrics=self._runtime._metrics,
            episode_metrics=MappingProxyType(self._runtime._metrics_manager.episode_metrics),
        )

    def _begin_step_metrics(self) -> None:
        self._runtime._metrics_manager.begin_step()

    def _finalize_initial_state(self) -> None:
        self._runtime._finalize_initial_state()

    # -- Control-step phases ----------

    def _prev_physics_step(self) -> None:
        self._runtime._sim_reset_requested.fill_(False)
        super()._prev_physics_step()

    def _pre_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        """Transition phase hook: the step is starting.

        ``state.obs`` is the published starting observation ``s_t`` and stays
        unchanged through all three phase hooks. Other state fields are live
        transition outputs, already cleared for this step, not a snapshot of
        the previous result. The action has not been applied yet, so action-state
        views still expose the previous transition's raw actions.
        """

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        self._pre_action(actions, state)
        self._runtime._apply_actions(actions)
        self._post_action(actions, state)

    def _post_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        """Transition phase hook: action and step-event outputs are ready.

        Action terms have processed the action and step events have filled
        their buffers. The merged write program has not executed yet; it runs
        at the start of physics_step. ``current()``/``previous()`` expose this
        step's raw action and its predecessor. Physics has not stepped yet;
        ``state.obs`` still contains the published starting observation.
        """

    def physics_step(self) -> None:
        self._runtime._advance_physics(self.engine_error_codes)

    def _post_physics(self, state: ArrayEnvState) -> None:
        """Transition phase hook: physics has advanced.

        Simulator views contain the advanced physical state; reward and
        termination have not been evaluated yet. ``state.obs`` still contains
        the starting observation, not the endpoint: observation publication
        happens later, after evaluation and any automatic reset.
        """

    def compute_transition(self, state: ArrayEnvState) -> None:
        with self.perf.scope("read_inputs"):
            self._runtime._refresh_sim_reads()
        with self.perf.scope("evaluate"):
            self._post_physics(state)
            self._execute_evaluate_kernel()

    @property
    def has_truncation(self) -> bool:
        """A configured timeout term can truncate independently of the episode limit."""
        return any(term.time_out for term in self._runtime._termination_manager.terms.values())

    def _execute_evaluate_kernel(self) -> None:
        """Evaluate rewards and terminations against the current command."""
        self._runtime.evaluate(self._truncated)

    def _pre_compute_observation(self) -> None:
        self._runtime._observation_manager.begin_step()

    def compute_observation(self, state: ArrayEnvState) -> None:
        """Publish a pending step once; reset and previously sampled endpoints are cached."""
        with self.perf.scope("observe"):
            self._runtime._observation_manager.commit()

    # -- Reset ----------

    def reset(self, env_ids: torch.Tensor | None = None, sim_reset_ids: torch.Tensor | None = None) -> ArrayEnvState:
        """Reset episode lanes fully and sim-reset the rest in one pass.

        ``env_ids`` and ``sim_reset_ids`` are integer torch tensors (the
        manager frontend's public currency).

        Call ``reset()`` for a fresh batch. Pass an empty ``env_ids`` tensor
        and explicit ``sim_reset_ids`` for simulator-only resets.
        Episode lanes (``env_ids``) run episode_reset events before manager
        resets; sim-reset lanes (``ctx.sim_reset_requested`` set
        mid-transition) skip them — with no lane terminating, they would not
        change any state. Both sets join one reset-kernel run: command
        ``reset`` hooks (with ``episode_reset`` marking episode lanes)
        resample lane state, the configured sim reset terms rewrite simulator
        rows, and kernel inputs are reread once for the union. A simulator-only
        call does not publish. Any episode reset samples the full batch once:
        new episodes repeat-fill history, while other rows append a sample
        without advancing their physics or episode clocks.

        Nonempty current episodes finish before their reductions are cleared;
        zero-step resets produce no samples. Read ``state.episode_metrics``
        after the final reset in this boundary and record it once before the
        next step or full reset. Selected resets append to the same outputs.
        """
        if env_ids is None:
            if sim_reset_ids is not None:
                raise ValueError("Pass explicit env_ids (empty for simulator-only reset) with sim_reset_ids.")
            return super().reset()
        env_ids = self._normalize_reset_ids(env_ids)
        if sim_reset_ids is not None:
            sim_reset_ids = self._normalize_reset_ids(sim_reset_ids, "sim_reset_ids")
            if env_ids.numel() and sim_reset_ids.numel():
                # Episode reset wins when the public caller supplies overlapping sets.
                sim_reset_ids = sim_reset_ids[~torch.isin(sim_reset_ids, env_ids)]
        self._execute_reset(env_ids, sim_reset_ids)
        return self._finish_selected_reset(env_ids)

    def _clear_failed_rewards(self) -> None:
        self._runtime._reward_manager.clear_failed_rewards(self.engine_error_mask)

    def _reset_done_envs(self) -> None:
        """Reset done lanes and requested sim-reset lanes in one pass.

        Sim-reset requests (command terms setting ``ctx.sim_reset_requested``
        mid-transition) join the episode resets in a single reset-kernel run.
        They are not episode boundaries: lanes that also finished their episode
        take the full reset path only, and episode bookkeeping stays untouched
        for sim-reset-only lanes.
        """
        with self.perf.scope("done_mask"):
            done = self.state.terminated | self._truncated
            sim_reset_mask = self._runtime._sim_reset_requested[:, 0]
            sim_reset_ids = torch.nonzero(sim_reset_mask & ~done, as_tuple=False).flatten()
            env_ids = torch.nonzero(done, as_tuple=False).flatten()
        if not env_ids.numel() and not sim_reset_ids.numel():
            return
        if env_ids.numel():
            self._clear_engine_error_rewards()
        with self.perf.scope("reset_envs"):
            self._execute_reset(
                env_ids,
                None if not sim_reset_ids.numel() else sim_reset_ids,
            )

    def _execute_reset(self, env_ids: torch.Tensor, sim_reset_ids: torch.Tensor | None = None) -> None:
        """Torch-control-plane reset shared by the public wrapper and the
        internal auto-reset flow."""
        if env_ids.numel():
            self._runtime._reset_task_rows(env_ids)
        # Bool (K,) flags align with the merged env_ids: True for full episode
        # resets (also initialization/explicit restarts), False for sim-only
        # resets that continue the episode. They do not encode termination.
        # Context remains whole-batch and never carries reset-pass scratch.
        episode_ids = env_ids
        episode_reset = torch.ones_like(env_ids, dtype=torch.bool)
        if sim_reset_ids is not None and sim_reset_ids.numel():
            episode_reset = torch.cat([episode_reset, torch.zeros_like(sim_reset_ids, dtype=torch.bool)])
            env_ids = torch.cat([env_ids, sim_reset_ids])
        if env_ids.numel():
            self._reset_sim_rows(env_ids, episode_reset)
        if episode_ids.numel():
            self._episode_steps.index_fill_(0, episode_ids, 0)

    def _reset_sim_rows(self, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self._runtime._reset_sim_rows(env_ids, episode_reset)

    def _publish_reset_observation(self, env_ids: torch.Tensor) -> None:
        """Sample all lanes once; only episode-reset rows repeat-fill history."""
        self.compute_observation(self.state)
