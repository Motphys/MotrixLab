# Manager actuator control delay

## Summary

Actuator delay execution belongs to Manager control processing, not to SimBackend. Its settings are declared alongside the actuator configuration, without modifying native actuator physics.
`ActuatorCfg.delay_min_lag/delay_max_lag` declare reset-fixed control lag on physical actuator groups; Manager consumes these settings without backend delay behavior.
`ActuatorControlManager` owns requested/applied controls and routes Action control requests through a
single control history. The delay algorithm knows only actuator columns and control values: no joint,
position/motor classification, transmission, or gear mapping. DirectEnv rejects nonzero delay configurations; direct backend writes are immediate.

## Configuration

```python
from motrix_env_core.config.scene.actuator import RefActuatorCfg

cfg.scene.objs.robot.actuators = {
    "robot": RefActuatorCfg(delay_min_lag=0, delay_max_lag=1),
}
```

Lag bounds are inclusive nonnegative integers measured in Manager control ticks. Imported wrappers select entity-local actuator names, and each physical actuator declaration defines a delay group. Groups must be disjoint and nonempty.
One lag is sampled per group and environment on reset, shared within the group and fixed until its next reset.
Equal bounds do not merge groups. Delay applies to final actuator controls, not raw policy action history,
feedback, gain overrides, or physical state. All-zero lag configurations use the native write path with no history.

## Physical actuator configuration and compilation

- `None` preserves the imported model; `{}` removes all imported actuators.
- A nonempty dictionary containing only new `JointActuatorCfg` declarations
  replaces imported actuators. Dictionary keys become entity-local actuator names.
- If any `RefActuatorCfg` is present, all imported actuators remain in their
  original order, including those not selected by a wrapper. New declarations
  append in dictionary order. New names must not collide with imported names;
  new joint targets must not overlap imported joint actuator targets or each other.
- `RefActuatorCfg(names: tuple[str, ...] | None = None, patterns: tuple[str, ...] |
  None = None)` selects imported, entity-local **actuator** names, not joint names.
  The two fields are exclusive; both absent means all imported actuators, never
  newly appended actuators. Names must exist; each regex must full-match at least
  one name. Overlapping selections, including overlapping patterns in one wrapper
  or wrappers with identical delay bounds, are errors. Wrapper dictionary keys
  identify reference groups and never rename imported actuators.
- `JointActuatorCfg` owns `joint_name`, `ctrl_range`, and `force_range`;
  `MotorActuatorCfg` and `PositionActuatorCfg` derive from it. A new declaration is
  one physical joint actuator. A wrapper references selected imported actuators.
- Wrapper-only compilation does not edit actuator physics or keyframe control and
  activation values. Replacement, removal, and mixed append reset all keyframe
  control/activation state to zero, preserving joint pose/velocity state. This
  deliberately avoids interpreting old keyframe actuator layouts after structural
  changes. MotrixSim MSD does not expose keyframe activation state.

## Ownership and execution

- `manager.control_delay.ActuatorDelayRuntime` owns requested/applied tensors, ring history, reset-fixed
  lags and the Tensor cursor. It receives resolved actuator indices and explicit control tensors only.
- `manager.control.ActuatorControlManager` resolves configured selectors and uses
  `bind_prephysics_writes(merged)` only to bind the single merged Action-controls + step-state write plan
  and its requested-control buffers. It has no general `compile_writes` entry point.
  Only ActionTerm declares and fills actuator controls. Every Event mode (reset, step, interval)
  prohibits `CtrlTargetsWrite`, including nested arguments and function defaults.
- `EventManager` does not depend on the control manager: it compiles interval programs directly through
  native `SimBackend.compile_writes`. `ResetManager` likewise compiles its native reset write program directly.
- In `apply_action`, after action-shape validation, the environment executes due interval events first.
  The fused action-processing + step-event kernel then computes outputs into buffers without submitting them.
  Interval writes do not implicitly refresh reads: action and step-event Queries still read the latest refresh snapshot.
- Immediately before a positive-substep physics call, Manager advances history exactly once, submits one
  native plan containing step-state writes and full applied controls, then invokes `SimBackend.step`.
  Applied controls are held throughout all native physics substeps. Zero-substep calls do not advance history.
  Failure does not roll back the control tick.
- Backend write programs always write supplied controls directly. Simulator step never updates delay state.
  Control queries read applied native values, not requested buffers. Requested buffers are independently
  owned and never overwritten by delayed applied output.

The control manager compiles tensor routing/history updates using the shared Manager compilation policy;
native reads, writes and physics remain outside those graphs. No engine handle enters the delay runtime.
The Manager owns this component; this is not a generic Direct/Manager pipeline abstraction.

## Reset seeds

`ResetManager` directly compiles `SimBackend.compile_writes(..., reset=True)` and executes that native
plan once, performing ordinary native reset and declared state writes. If another legal source supplies
explicit reset controls in the future, those writes must be part of the same native reset plan;
Manager reset Events cannot supply them.
After execution, `controls.reset(ids)` only refreshes a private full-actuator control query for reset rows
and copies actual native controls into internal requested/applied tensors and every history slot,
resampling lag only for reset rows. It never submits another native control write or advances the
control clock. Other rows and the shared cursor are untouched. Read arenas remain borrowed read-only data.

The delay layer never derives actuator targets from joint coordinates, assumes unit gear, or forces motor
controls to zero. Native reset controls are not a promise of holding the final reset pose.
All Event modes prohibit `CtrlTargetsWrite`; the control manager does not compile or route reset writes.
Action owns any control targets a task needs, including actuator-coordinate or transmission conversion.
There is no special ActionTerm reset-controls API.
No joint-to-control inference or transmission policy is embedded in delay.

Construction allocates no random lag sample; formal environment initialization resets before the first tick.
XML export and deployment do not automatically inherit Manager delay settings.
