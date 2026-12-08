# Physics parameter randomization

## Summary

This design defines opt-in Manager reset randomization for seven physical
parameters, including a numerically bounded, physically realizable inertia
sampler. It covers nominal/effective reads, write ownership and reset semantics.

The backend-neutral declarations in `motrix_env_core.sim.write` support joint
armature, passive damping and friction loss, actuator force bounds, link inertia,
and geom contact response/impedance. Matching queries in `sim.model` return
nominal model parameters; queries in `sim.read` return per-instance effective
values. The MotrixSim implementation requires the pinned nightly runtime.

## Manager reset terms

`motrix_env_core.mdp.randomization` provides opt-in `EventCfg` implementations
with `mode="reset"` by default for these seven properties. Add them to `cfg.events`; no built-in task enables
them by default. The existing reset program resets selected simulator rows and
then applies the sampled values. Terms sample on initialization, episode reset
and sim-only reset alike. Values persist between simulator resets, not across
them. Sampling uses the Manager's shared Torch random source.

Randomization configurations automatically declare their required nominal
`ModelQuery` objects through `EventCfg.model_queries()`. The default event
implementation returns no queries; `ManagerBasedEnvCfg.model_query_cfgs` merges
the declarations from its events with explicitly configured model queries.
Each randomization query is derived from the term's own selector, preserving its
target tuple and ordering without separate user wiring or selector misalignment.
Scale-based terms and inertia bind to this immutable nominal metadata; every
sample starts from it, never the previous effective value, preventing cumulative
scale drift. Absolute joint sampling and contact impedance need no nominal query.

For example, when assembling a G1 configuration in Python:

```python
from motrix_env_core.mdp.randomization import (
    JointDampingRandomizationCfg,
    LinkInertiaRandomizationCfg,
)

links = ("pelvis",)
terms = cfg.events.to_dict()  # Preserve the task's existing events.
terms["inertia"] = LinkInertiaRandomizationCfg(
    links=links,
    log_scale_range=(-0.1, 0.1),
    shear_range=(-0.05, 0.05),
)
terms["joint_damping"] = JointDampingRandomizationCfg(
    joints=("left_hip_pitch_joint",),
    value_range=(0.01, 0.1),
)
cfg.events = terms
```

These ranges illustrate the interface, not recommended training hyperparameters.
The three joint terms accept `value_range` for absolute uniform sampling,
including parameters whose nominal value is zero; when provided it takes
precedence over `scale_range`. Otherwise they use nominal multiplicative scales.
Actuator force range sampling uses one positive scale for both bounds of each
actuator, preserving asymmetry and ordering. Unlimited bounds cannot be scaled;
use finite model bounds or a custom reset term with `ActuatorForceRangeWrite`.

Contact response scales `[timeconst, dampratio]` together. Direct-form spring
getter sentinels are not valid nominal input. Contact impedance uses explicit
component ranges `[d0, dmax, width, middle, power]`, with non-overlapping d0/dmax
ranges. Shared physics-material slots share effective values (last write wins);
explicit contact pairs are unaffected. Valid positive response values are not
a simulation-stability guarantee: choose time constants appropriate for the
physics timestep. Construction rejects float32 overflow/underflow of the
response-to-spring conversion.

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
C is validated using float64 at construction; semidefinite ideal planar/linear
bodies are rejected. Conservative bounds on `||A||`, `||A^-1||` and the nominal
condition number reject ranges that could erase the runtime dtype's numerical
margin or exceed its normal representable range. This may reject some ranges
whose individual samples would be valid; there is no runtime rejection loop,
projection or clipping that silently changes the distribution.

Runtime operations are batched Torch and compile-friendly; no per-environment
Python loop, eigendecomposition or host check runs during sampling. Zero
perturbation reproduces nominal inertia. The resulting six entries are
`[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` in link-local axes about the current COM, not a
principal-axis diagonal or mass-normalized tensor. Mass and COM overrides remain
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
