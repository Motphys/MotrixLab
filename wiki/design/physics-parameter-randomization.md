# Physics parameter randomization

## Summary

This design defines opt-in Manager reset randomization for physical
parameters, including a numerically bounded, physically realizable inertia
sampler. It covers nominal/effective reads, write ownership and reset semantics.

The backend-neutral declarations in `motrix_env_core.sim.write` support joint
armature, passive damping and friction loss, actuator force bounds, link inertia,
world gravity, geom friction and contact response/impedance. Matching queries in `sim.model` return
nominal model parameters; queries in `sim.read` return per-instance effective
values. The MotrixSim implementation uses the pinned MotrixSim 1.1.0 runtime.

## MotrixSim 1.1 parameter bindings

Both CPU and Warp support per-world gravity. Bind `model.GravityQuery()` as
the nominal vector `(3,)`, `write.GravityWrite()` as the output and a three-axis
amplitude to `randomize_parameter_offset`. Manager events fill compact `(K, 3)`
rows in m/s². Use `read.GravityQuery()` for the effective `(N, 3)` snapshot.
Nonfinite vectors leave the current value unchanged.

For persistent loads use `links.write.external_wrench` on either backend.
The last finite vector per dynamic link applies on each substep. Its first three
components are world force in N and the last three are world torque in N·m
about the effective COM. A single link takes `(N, 6)` and a tuple takes
`(N, L, 6)`. A zero vector removes the load. Both reset modes clear selected
loads before applying new writes, independently of parameter preservation.

On CPU, `links.principal_moments` and `links.principal_axes` use native
`read.LinkPrincipalMomentsQuery` and `read.LinkPrincipalAxesQuery` bindings.
They preserve the stored order and the sign of the principal-to-link xyzw
quaternion. The nominal inertia and contact parameters come directly from
the compiled model. Warp supports geom friction, response and impedance
overrides and lacks effective link inertia access.

## Manager reset terms

`motrix_env_core.mdp.randomization` provides numerical sampling functions for
explicit `FuncEventCfg(func=..., params=..., mode="sim_reset")` declarations. Add them
to `cfg.events`; no built-in task enables them by default. The existing reset program resets selected simulator rows and
then applies the sampled values. Terms sample on initialization, episode reset
and sim-only reset alike. A reset with `reset_overrides=True` restores defaults before applying writes.
With `reset_overrides=False`, unmodified overrides persist across the reset. Sampling uses the Manager's shared Torch random source.

Configurations declare explicit selector Writes and typed `SimModelDeclaration` leaves in functional
`params`. Before model compilation, the framework recursively collects only directly declared
`ModelQuery` leaves, including nested Mappings and function defaults, and deduplicates them by value.
Ordinary Inputs read already compiled metadata and carry no indirect query dependencies;
`EventCfg` has no `model_inputs()` or query-declaration hook. Each randomization
query preserves the term's target tuple and ordering without separate user wiring.
Joint scale and contact response terms bind their `nominal` parameter to selector
`default_` properties returning a `ModelQuery`, which inherits the `SimModelDeclaration` resolve protocol.
Actuator force ranges bind `motrix_env_core.sim.model.ActuatorForceRangeQuery`
(or `ActuatorSelector(...).default_force_range`). Resolution reads nominal model metadata,
not a live backend query. For instance, `actuators.force_range` reads per-environment bounds
including overrides, while `actuators.default_force_range` supplies the immutable sampling baseline.
These nominal values
have no additional clone, shape, finiteness, ordering, float32 range or
response-derived spring preflight. Configuration assembly owns sampling operations
and range constraints, including cross-component contact impedance constraints.
The ordinary `randomize_link_inertia` event function binds a nominal
`LinkInertiaQuery` as `nominal`. Each dispatch converts that read-only tensor to
central second moments, validates physical realizability and sampling bounds,
then samples and fills both principal-moment and principal-axis Write buffers. It retains no preparation cache
and introduces no event initialization hook or derived model Input. Tensor-valued
physical checks use graph-compatible assertions, preserving fullgraph execution
without bypassing invalid-input rejection. Static shape, dtype and range errors
raise `ValueError`; failed numerical physical checks raise `RuntimeError`. All event functions take `ctx` and `env_ids`
first, then explicitly bound parameters. Writes are collected once from the complete
parameter tree; `writes` or `sim_writes` may name an ordinary Mapping parameter,
but neither name injects an output mapping. Custom `EventTerm` descriptors use the
same binding contract rather than a separate write declaration.
Scale-based terms and inertia bind to this immutable nominal metadata; every
sample starts from it, never the previous effective value, preventing cumulative
scale drift. Absolute joint sampling and contact impedance need no nominal query.

For example, when assembling a G1 configuration in Python:

```python
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.mdp.randomization import (
    randomize_link_inertia,
    randomize_parameter,
)
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

links = LinkSelector("robot", names=("pelvis",))
joints = JointSelector("robot", names=("left_hip_pitch_joint",))
terms = cfg.event_cfgs()  # Preserve the task's existing events.
terms["inertia"] = FuncEventCfg(
    mode="sim_reset",
    func=randomize_link_inertia,
    params={
        "moments": links.write.principal_moments,
        "axes": links.write.principal_axes,
        "nominal": links.default_inertia,
        "log_range": (-0.1, 0.1),
        "shear_range": (-0.05, 0.05),
    },
)
terms["joint_damping"] = FuncEventCfg(
    mode="sim_reset",
    func=randomize_parameter,
    params={
        "output": joints.write.damping,
        "nominal": joints.default_damping,
        "ranges": (0.9, 1.1),
    },
)
cfg.events = terms
```

These ranges illustrate the interface, not recommended training hyperparameters.
`randomize_parameter` requires compact output shape `(K, T, *components)`, with
an explicit target axis even for one target. In the default `operation="scale"`
mode, nominal shape is `(T, *components)` and each environment/target pair draws
one multiplier from `ranges`, shared across all its components. A one-dimensional
nominal tensor denotes scalar targets, not a single vector target. Bind the model
query and Write with the same collection selector; for one link use
`LinkSelector(names=("pelvis",))`, not `names="pelvis"`.
`randomize_parameter` also accepts `operation="abs"` for absolute uniform
sampling, including parameters whose nominal value is zero. This mode samples
each output component independently and does not read `nominal` (an empty tensor
may be supplied), but its output must still retain the target axis.
`randomize_link_inertia` likewise requires nominal `(T, 6)` and compact outputs
`moments` `(K, T, 3)` and `axes` `(K, T, 4)`, including a single-link tuple; scalar nominal `(6,)` is unsupported.
Both functions borrow inputs read-only and fill already compact output rows
without indexing them again by `env_ids`.
Actuator force range sampling uses one positive scale for both bounds of each
actuator, preserving asymmetry and ordering for finite ordered nominal bounds.
Use finite model bounds or a custom reset term with `ActuatorForceRangeWrite`;
the numerical function does not separately preflight nominal bounds.

Contact response scales `[timeconst, dampratio]` together. Use positive nominal
time constants and damping ratios, not direct-form spring getter sentinels. Contact impedance uses explicit
component bounds `lower` and `upper` in `[d0, dmax, width, middle, power]` order.
Configuration assembly must ensure finite ordered bounds, `0 <= d0 <= dmax <= 1`,
positive width, `0 < middle < 1`, and power at least one; d0/dmax ranges must not overlap. Shared physics-material slots share effective values (last write wins);
explicit contact pairs are unaffected. Valid positive response values are not
a simulation-stability guarantee: choose time constants appropriate for the
physics timestep. The numerical function does not preflight the derived
response-to-spring conversion's float32 range.

## Physically realizable inertia

Inertia entries cannot be perturbed independently: positive definiteness alone
does not enforce principal-moment triangle inequalities. The implementation is
inspired by mjlab's pseudo-inertia congruence randomization, specialized to keep
mass and COM unchanged:

1. Convert nominal COM inertia to the central second mass moment
   `C = tr(I)/2 E - I`.
2. Sample three log-axis stretches and three shears, constructing the invertible
   upper-triangular matrix
   `A = [[exp(d0), s0, s1], [0, exp(d1), s2], [0, 0, exp(d2)]]`.
3. Transform `C' = A C Aᵀ`, then recover `I' = tr(C') E - C'`.

Strict positive definiteness of C implies positive principal inertias and strict
triangle inequalities. Congruence preserves this in exact arithmetic. Nominal
C is validated using float64 on each dispatch; semidefinite ideal planar/linear
bodies are rejected. Conservative bounds on `||A||`, `||A^-1||` and the nominal
condition number reject ranges that could erase the runtime dtype's numerical
margin or exceed its normal representable range. This may reject some ranges
whose individual samples would be valid; there is no runtime rejection loop,
projection or clipping that silently changes the distribution.

Runtime operations are batched Torch and compile-friendly, with no per-environment
Python loop. Each inertia dispatch performs conversion, eigendecomposition and
graph-compatible physical checks before sampling; other terms only sample. Zero
perturbation reproduces nominal inertia. The sampler diagonalizes `C'` and sums each pair of eigenvalues to obtain
principal moments about the current COM. Its right-handed eigenbasis gives the
principal-to-link `xyzw` quaternion. The two writes are independent. Nominal and
effective reads use `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` in link-local axes. Mass and COM overrides remain
independent and no parallel-axis translation is performed.

## Readback and validation

Writes inherit `ParameterOverrideWrite`, so `sim.compile_writes()` invalidates
selected effective-parameter cache rows automatically. Effective readers refresh
on their next execution and report values actually accepted by the backend,
not requested values. Direct native mutations require explicit invalidation.

Tests cover nominal/effective separation, ordered and multi-DOF selectors,
selected-row writes/reset/cache behavior, physical inertia invariants, sampling
bounds, and Dynamo fullgraph capture. A real G1 Manager smoke run additionally
exercises all seven terms through initialization, selected episode and sim-only
reset, and stepping with the normal compiled Manager runtime. These checks do
not establish training convergence, performance or hardware safety.
