# SimBackend: Decoupling from the Simulator

All simulation interaction in `DirectRLEnv` and `ManagerBasedRLEnv` goes through the backend-neutral
`SimBackend` interface (held as `self.sim`). No concrete simulator type crosses the core boundary —
the same environment code runs on any backend implementing that interface.

## Compiling three kinds of programs

Environments compile three kinds of programs against `self.sim` at construction; each step then only
writes small buffers and calls `execute()`:

- `compile_model(queries)`: model queries — structural information that does not change during
  simulation (actuator lists, joint limits, ...);
- `compile_reads(queries)`: simulation data reads (joint positions, velocities, link poses, ...);
  each `execute(env_ids)` refreshes the batch, and results are indexed by the keys used at declaration;
- `compile_writes({name: SimWrite})`: write programs compiled through the backend. Control targets use `CtrlTargetsWrite`;
  reset writes (initial poses, ...) pass `reset=True`. Fill `buffer(name)` first, then call
  `execute(env_ids)`.

Division of labor between the workflows: a `DirectRLEnv` compiles these programs in its own constructor
(see the minimal example in [Writing DirectRLEnv Environments](direct_env.md)); a `ManagerBasedRLEnv` generates
them from consumer declarations in term parameters and Action / Command config `simbinding`, so users normally never touch them directly
(see [Writing ManagerBasedRLEnv Environments](manager_env.md)).

Compiler hooks are backend-private; consumers use these three backend methods, not compiler properties.
Read a declared model result with `query.resolve(model, context="task setup")`; this only looks up
an already compiled value. Results are indexed by the original declaration. Each model compilation
deduplicates equal original declarations; resolving to the same concrete targets does not guarantee shared results.

Every targeted live Query and every Write requires `selection`; raw target arguments and implicit
target defaults are not consumer APIs. Use entity-local selectors, explicit exact-engine selectors,
or `ActuatorSelector(entity=None)` for all-scene controls. Global `Dof*Query()` reads need no selection.
The target-specific selector reference is in [Writing ManagerBasedRLEnv Environments](manager_env.md#queries-queries).

Selectors purely resolve names to engine targets. A single link returns a string; a collection returns
an ordered tuple even for one target. Body roots use `BodySelector(entity="robot")` or
`BodySelector(entity=None, names=...)`: entity roots and string names resolve to scalars, while tuples
retain the body axis across numerical Queries and Writes. Body-joint collections require equal
coordinate widths; single-body structural queries require scalar selections.
The framework uniformly resolves live Query targets at construction through the backend's `entity_map`.
Keys in `compile_reads({key: query})` are outer logical names, separate from Query target selection.
Live Queries and Writes have no `.resolve()` or resolved state and are never replaced by exact-target declarations.
Read compilers may share physical reads with the same source, ordered targets, and logical shape;
every key remains available. `ReadProgram.query(key)` returns its original declaration,
and `ReadProgram.view(key)` reads the corresponding Tensor view.
Write hooks receive concrete targets, not the whole Write object. Write declarations keep separate
buffers rather than being merged; parameter-write and reset invalidation semantics stay unchanged.

These simulator programs are separate from Manager's `torch.compile` numerical kernels.
Normal observation publication includes postprocessing and history assembly; reset kernels
include compact-output preparation and scatter. Native simulator I/O and dynamic host-side
row selection remain outside those graphs. Manager owns actuator-target delay and its compiled tensor
processing; native control submission and physics stepping remain outside it. Direct backend control
writes remain immediate, and DirectRLEnv does not support nonzero delay settings.
These boundaries do not imply that a whole `env.step()` is one compiled graph or establish a
performance improvement.

## Choosing and registering a backend

- The backend is a construction-time string: creating an environment with `backend=None` selects the
  registered default backend (currently `motrixsim`); pass a backend name explicitly, or use
  `registry.make(..., sim="motrixsim")`.
- Backends are lazily discovered through the `motrix_env.sim_backends` entry-point group: a third-party
  simulator plugs in by registering a `SimBackend` factory in that group, at zero import cost.
- `motrix_env_mujoco` only compiles MuJoCo scenes and is not a training backend.
