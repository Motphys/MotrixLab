# MotrixSim Backends

`motrix-env-motrixsim` binds the backend-neutral sim boundary of
[`motrix-env-core`](../motrix_env_core) to the MotrixSim simulator:

- `MotrixSimBackend` runs physics on CPU.
- `MotrixSimWarpBackend` runs physics on NVIDIA GPUs with the optional `motrix-env-motrixsim[gpu]` extra.
- `MotrixSimSceneCompiler` builds the host model from a declarative `SceneCfg` for both backends.

The package registers `motrixsim` as the default simulator through the
`motrix_env.sim_backends` entry-point group. The registry selects the implementation
from the simulation device, such as `cpu` or `cuda:0`, and loads it on demand.

```python
from motrix_env_motrixsim.compiler import build_scene_model

model = build_scene_model(scene_cfg)
```

Both backends publish reads into stable snapshots. Partial reads refresh only the selected worlds.
CPU compiled resets use the native reset program. Warp resets restore the selected worlds' joint
positions, velocities and actuator controls through the SDK's public arrays. Both paths preserve
mocap poses unless explicitly written. Solver state and numerical diagnostics on GPU belong to the SDK.
MotrixSim GPU 1.0.0 exposes diagnostics and exceptions rather than per-world step statuses.

## GPU capability status

MotrixLab pins MotrixSim Core and GPU to 1.0.0.

Warp supports joint, floating-base, mocap and actuator-control state writes, masked resets,
kinematic reads, supported native sensor values, geom-pair collisions, and actuator kp and
damping writes. A ContactSensor is served only when it is declared through `ContactSensorCfg`
for one geom pair and requests only the `found` field. Warp publishes that pair's collision bit
as 0/1, while the CPU engine publishes the number of matching contact points; consume the value
as a boolean (`value > 0`). Sensors declared any other way, for example in raw XML, are rejected
at compilation. Examples include `cartpole`, `dm-cheetah`, `anymalc-walk-flat` and
`franka-lift-cube`.

Warp raises `NotImplementedError` when compiling these declarations:

- Link and body contact forces, ContactSensors outside the `found`-only single-pair form, and
  touch, actuator or raycast camera sensors.
- Per-world writes for link mass or center of mass, and geom friction or size.
- Queries for live parameter overrides. Static model metadata remains available.

Collision-backed reads reflect the last physics step, never a pose written by a reset. A
`GeomPairCollidingQuery` whose answer must reflect a written pose declares `pose_fresh=True`;
Warp rejects such a query when reads are compiled, because its collision table only refreshes
on a physics step. `dm-quadruped-*` and `dm-finger-*` use it for reset rejection sampling and
therefore require the CPU backend. Queries read after a physics step keep the default
`pose_fresh=False`. Tasks that need the features above, including the default G1 and Go2
walking configurations and G1 WBT dance, require the CPU backend.

The physics CUDA graph is recorded when the backend is constructed. MotrixSim GPU 1.0.0 bakes
the model options into that graph: code that changes `backend.model.options` afterwards has to
call `backend.model.invalidate_bindings(backend.data)` for the change to take effect.

See the [GPU backend design notes](../wiki/design/motrixsim-gpu.md) for SDK limitations and validation details.
