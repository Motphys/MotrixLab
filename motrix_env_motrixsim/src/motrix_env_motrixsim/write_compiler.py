# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim compiler and executable program for declarative sim writes."""

import motrixsim as mtx
import numpy as np
import torch
from motrixsim import write as mtx_write

from motrix_env_core.sim.write import WriteProgram
from motrix_env_motrixsim_common.rows import checked_host_rows
from motrix_env_motrixsim_common.write_targets import HostWriteCompiler, ResolvedWrite

_NATIVE_WRITES = {
    "joint_position": mtx_write.BodyJointPosition,
    "joint_velocity": mtx_write.BodyJointVelocity,
    "joint_quaternion": mtx_write.JointQuaternion,
    "joint_angular_velocity": mtx_write.JointAngularVelocity,
    "body_position": mtx_write.BodyPosition,
    "body_rotation": mtx_write.BodyRotation,
    "body_linear_velocity": mtx_write.BodyLinearVelocity,
    "body_angular_velocity": mtx_write.BodyAngularVelocity,
    "add_body_linear_velocity": mtx_write.AddBodyLinearVelocity,
    "kinematic_position": mtx_write.BodyPosition,
    "kinematic_rotation": mtx_write.BodyRotation,
    "actuator_kp": mtx_write.ActuatorKpOverride,
    "actuator_damping": mtx_write.ActuatorDampingOverride,
    "link_mass": mtx_write.LinkMassOverride,
    "link_com": mtx_write.LinkCenterOfMassOverride,
    "geom_friction": mtx_write.GeomFrictionOverride,
    "geom_size": mtx_write.GeomSizeOverride,
    "joint_armature": mtx_write.JointArmatureOverride,
    "joint_damping": mtx_write.JointDampingOverride,
    "joint_friction_loss": mtx_write.JointFrictionLossOverride,
    "actuator_force_range": mtx_write.ActuatorForceRangeOverride,
    "link_inertia": mtx_write.LinkInertiaOverride,
    "geom_contact_response": mtx_write.GeomContactResponseOverride,
    "geom_contact_impedance": mtx_write.GeomContactImpedanceOverride,
}


class MotrixSimWriteCompiler(HostWriteCompiler):
    """Bind validated writes to a native CPU plan and its value buffers."""

    def __init__(self, model: mtx.SceneModel, data: mtx.SceneData) -> None:
        super().__init__(model)
        self._data = data

    def _bind_program(self, fields: dict[str, ResolvedWrite], *, reset: bool, refresh: bool) -> WriteProgram:
        native_fields: dict[str, mtx_write.WriteSource] = {}
        for name, field in fields.items():
            if field.channel == "control":
                native_fields[name] = mtx_write.ActuatorCtrls(list(field.targets) or None)
            else:
                native_fields[name] = _NATIVE_WRITES[field.channel](list(field.targets))
        buffers: dict[str, torch.Tensor] = {}
        native_program = None
        if native_fields or reset:
            native_program = self._model.compile_write(native_fields, reset=reset, forward_kinematic=refresh).allocate(
                self._data
            )
            for name in native_fields:
                buffers[name] = torch.from_numpy(native_program[name])
        return _MotrixSimWriteProgram(self._data, buffers, native_program)


class _MotrixSimWriteProgram(WriteProgram):
    """Compiled MotrixSim writes with program-owned value buffers."""

    def __init__(
        self,
        data: mtx.SceneData,
        buffers: dict[str, torch.Tensor],
        native_program: mtx_write.WriteProgram | None = None,
    ) -> None:
        self._data = data
        # The tensors alias the native program's numpy buffer storage; writes
        # through them reach the native side directly.
        self._tensors = dict(buffers)
        self._native_program = native_program

    def buffer(self, name: str) -> torch.Tensor:
        return self._tensors[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        ids = None if env_ids is None else checked_host_rows(env_ids, self._data.shape[0])
        if ids is not None and not ids.size:
            return
        if self._native_program is not None:
            self._native_program.execute(self._data, env_ids=None if ids is None else np.sort(ids))


__all__ = ["MotrixSimWriteCompiler"]
