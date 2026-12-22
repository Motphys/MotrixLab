# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""SuperMimic provider configuration.

The plugin registers these typed defaults in Hydra's ``algo_base`` group.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentCfg:
    """Network shapes and per-update batch sizes."""

    hidden: int = 0
    z_dim: int = 32
    # Polyak average of the policy weights (decay per update, 0 = off);
    # checkpoints store the average as 'pi_avg'; 'pi'/'pi_live' keep live weights.
    pi_ema: float = 0.995
    # Semi-implicit world-model integration:
    # velocities are predicted directly, positions follow them plus a small
    # learned correction — rollout positions stop compounding increment error.
    wm_structured: bool = True
    # Dedicated world-model MLP width; 0 falls back to ``hidden``.
    wm_hidden: int = 1024
    perception_latent_dim: int = 32
    policy_autocast: bool = True
    # Reference-action residual policy: the task's ``reference_action`` module
    # supplies the base action from the goal and the policy outputs a residual.
    pi_ref_skip: bool = True
    # Fraction of WM replay windows replaced by their task-mirror image
    # (batch augmentation; 0 disables).
    wm_mirror: float = 0.5


@dataclass
class PerceptionTrainerCfg:
    """Optimization and precision of learned sensor representations."""

    joint_optimizer: bool = False
    # OmegaConf resolves string-valued modes. The adapter validates none/running/ema.
    latent_norm: str = "running"
    recon_autocast: bool = False
    # Frames per auxiliary update; zero includes both endpoints of every window.
    recon_budget: int = 0
    normalize_latent_loss: bool = False
    target_encoder_fp16: bool = False
    compile_targets: bool = False


@dataclass
class TrainerCfg:
    """Update governance: warmup, update credit, imagination horizon, checkpoints."""

    iterations: int = 3000
    buffer_steps: int = 1000
    utd: float = 0.4
    horizon: int = 32
    wm_window: int = 8
    wm_batches: int = 5
    wm_batch: int = 2048
    pi_batch: int = 2048
    warmup_steps: int = 64
    wm_only_iters: int = 0
    lr: float = 4e-4
    lr_decay_iters: int = 250_000
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    log_every: int = 50
    ckpt_every: int = 500
    # Publish the final EMA actor for playback when policy averaging is enabled.
    save_ema_policy: bool = False
    # Policy-lr cosine anneal from x1 to pi_anneal_min after the decay ramp,
    # over pi_anneal_len updates. 0 disables this post-ignition anneal.
    pi_anneal_len: int = 1000
    pi_anneal_min: float = 0.1
    # Optimizer selection: "muon" puts Muon on hidden MLP matrices and fused
    # Adam on the rest; fused Adam is enabled only on CUDA.
    pi_opt: str = "muon"
    wm_opt: str = "muon"
    # Policy-lr multiplier applied before the one-shot decay trigger.
    pi_lr_mult: float = 4.0
    # One-shot policy-lr decay trigger: normalized training return threshold
    # (0 disables) or hard iteration deadline (0 disables), whichever first.
    lr_decay_ret: float = 0.75
    lr_decay_by: int = 1400
    lr_decay_len: int = 300
    # MLP autocast precision: "none" or "bf16" (CUDA only); geometry stays fp32.
    amp: str = "bf16"
    compile: bool = False
    compile_wm: bool = False
    # Fuse per-transition WM statistics and norm updates; requires CUDA.
    compile_wm_norms: bool = True
    compile_value_heads: bool = False
    compile_policy_observation: bool = False
    # Compile tensor-only kernels for each CUDA graph path; actor compilation
    # also fuses critic feature/target preparation outside the loss graph.
    # Each option requires its corresponding cuda_graph_*_loss flag.
    compile_actor_kernel: bool = True
    compile_wm_kernel: bool = True
    # Capture WM/actor losses on CUDA. Use the kernel flags for compilation inside capture.
    cuda_graph_wm_loss: bool = True
    cuda_graph_actor_loss: bool = True
    # Capture one critic MSE/backward/clip/Adam step; requires CUDA.
    cuda_graph_critic_step: bool = True
    # Cache normalized critic features across the critic Adam epochs.
    cache_critic_features: bool = True
    # Run the world-model updates on a side CUDA stream concurrently with the
    # actor update; the actor imagines with the WM of the iteration start
    # Requires CUDA; the async loop drives it.
    overlap_wm: bool = True
    perception: PerceptionTrainerCfg = field(default_factory=PerceptionTrainerCfg)


@dataclass
class CollectorCfg:
    """Collector process topology and policy snapshot cadence."""

    block_steps: int = 2
    queue_blocks: int = 8
    snapshot_every: int = 10
    worker_timeout: float = 180.0
    # Device for collector-side policy inference ("cpu" or "cuda[:i]").
    # Unindexed CUDA follows CUDA simulation, or cuda:0 with CPU simulation.
    policy_device: str = "cuda"


@dataclass
class SuperMimicCfg:
    device: str | None = "cuda:0"

    agent: AgentCfg = field(default_factory=AgentCfg)
    trainer: TrainerCfg = field(default_factory=TrainerCfg)
    collector: CollectorCfg = field(default_factory=CollectorCfg)
