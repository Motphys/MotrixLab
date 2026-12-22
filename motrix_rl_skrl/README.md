# Motrix RL SKRL

`motrix-rl-skrl` owns MotrixLab's SKRL integration: provider configuration, environment wrappers, PPO trainers and export
implementation. Its Python namespace is `motrix_rl_skrl`; typed configuration is `motrix_rl_skrl.config.SkrlCfg`.

The method is `skrl.ppo`, with Torch or JAX training backends. Installing `motrix-rl-skrl` includes SKRL and Torch;
`motrix-rl-skrl[jax]` adds the Linux-only JAX runtime. Workspace installation is managed by
`sh install.sh --skrl-torch` or `sh install.sh --skrl-jax`, which also selects the workspace GPU wheel profile.

Torch PPO stops the return trace at every episode boundary. With `time_limit_bootstrap` enabled,
it approximates the value at a pure timeout with the pre-action critic estimate, never the reset state.

The Torch backend retains observation, state and value normalization on Apple Silicon MPS using float32 running
statistics; CPU and CUDA retain SKRL's float64 statistics. Normalized checkpoints use the same SKRL state format
and can be exported with `mxlab export-onnx`. MPS throughput and long-run training quality are task-dependent.

The plugin depends on `motrix-rl` control-plane services and contracts, SKRL, and Torch. Only the additional JAX backend
libraries are optional within the plugin. This plugin is a required workspace root dependency for the built-in PPO demos;
the core package never depends on it. Discovery uses the `motrix_rl.frameworks` entry-point group:
`skrl = "motrix_rl_skrl.plugin:register"`. Registration declares provider capabilities and installs the algorithm
schema before Hydra task composition; it does not create a parallel task registry.
