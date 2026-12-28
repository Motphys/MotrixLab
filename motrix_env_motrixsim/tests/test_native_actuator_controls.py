# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Native backend stepping and imported actuator collection contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.scene.actuator import RefActuatorCfg
from motrix_env_core.config.scene.base import BodyCfg, SceneObjsCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_motrixsim import runtime


class _Data:
    def __init__(self, rows=2):
        self.shape = (rows,)
        self.dof_pos = np.zeros((rows, 0), dtype=np.float32)
        self.actuator_ctrls = np.zeros((rows, 1), np.float32)


class _Model:
    def __init__(self):
        self.actuators = [SimpleNamespace(index=0, name="motor", target_name="joint", target_type="joint")]
        self.num_actuators = 1
        self.sites = ()
        self.sensors = SimpleNamespace(names=[])
        self.calls = []
        self.statuses = []

    def get_body(self, name: str):
        assert name == "base"
        return SimpleNamespace(
            joints=(SimpleNamespace(name="joint"),), links=(), base_link=SimpleNamespace(name="base")
        )

    def step_n(self, data, substeps, result=None, *, post_kinematics=False):
        self.calls.append((substeps, data.actuator_ctrls.copy()))
        status = np.asarray(self.statuses.pop(0), dtype=np.int32) if self.statuses else np.zeros(data.shape, np.int32)
        if result is not None:
            result[:] = status if substeps else 0
        elif substeps and status.any():
            raise RuntimeError("native simulation failure")


@pytest.fixture
def native_backend(monkeypatch):
    model, data = _Model(), _Data()
    monkeypatch.setattr(runtime.MotrixSimSceneCompiler, "compile", lambda *args, **kwargs: model)
    monkeypatch.setattr(runtime.mtx, "SceneData", lambda *args, **kwargs: data)
    backend = runtime.MotrixSimBackend(SceneCfg(), SimCfg(), 2)
    return backend, model, data


@pytest.mark.parametrize("substeps", [0, 1, 4, 9])
def test_backend_keeps_single_native_batch_step(native_backend, substeps):
    backend, model, _ = native_backend
    backend.step(substeps)
    assert [n for n, _ in model.calls] == [substeps]


@pytest.mark.parametrize("contiguous", [False, True])
def test_backend_passes_through_native_status(native_backend, contiguous):
    backend, model, _ = native_backend
    model.statuses = [[0, 2]]
    storage = torch.full((4,), -1, dtype=torch.int32)
    result = storage[:2] if contiguous else storage[::2]
    backend.step(4, result)
    assert result.tolist() == [0, 2]
    assert len(model.calls) == 1
    assert model.calls[0][0] == 4


def test_backend_preserves_native_exception(native_backend):
    backend, model, _ = native_backend
    model.statuses = [[0, 2]]
    with pytest.raises(RuntimeError, match="native simulation failure"):
        backend.step(4)
    assert len(model.calls) == 1


@pytest.fixture
def imported_scene(tmp_path):
    path = tmp_path / "imported.xml"
    path.write_text("""<mujoco><worldbody><body name="base"><joint name="hinge"/>
      <geom type="sphere" size="0.1" mass="1"/>
      <body name="arm"><joint name="elbow"/><geom type="sphere" size="0.1" mass="1"/></body>
      <body name="hand"><joint name="wrist"/><geom type="sphere" size="0.1" mass="1"/></body>
      </body></worldbody><actuator>
      <position name="servo" joint="hinge" kp="7" kv="0.8" ctrlrange="-2 2" forcerange="-9 9"/>
      <motor name="motor_a" joint="elbow" gear="2" ctrlrange="-3 3" forcerange="-5 5"/>
      <motor name="motor_b" joint="wrist"/>
      </actuator></mujoco>""")
    return SceneCfg(
        objs=SceneObjsCfg(
            robot=BodyCfg(
                model=MjcfFileCfg(file=path),
                base_link_name="base",
                prefix="p_",
                suffix="_s",
            )
        )
    )


@pytest.mark.integration
def test_imported_parameters_and_local_regex_are_preserved(imported_scene):
    from motrix_env_core.sim.write import CtrlTargetsWrite

    reference = runtime.MotrixSimBackend(imported_scene, SimCfg(), 2)
    imported_scene.objs.robot.actuators = {"motors": RefActuatorCfg(patterns=("motor_.*",))}
    backend = runtime.MotrixSimBackend(imported_scene, SimCfg(), 2)
    from motrix_env_core.sim.model import ActuatorTypeQuery
    from motrix_env_core.sim.selection.actuator import ActuatorSelector

    servo = ActuatorSelector(names=("servo",))
    queries = {
        "kp": servo.default_kp,
        "damping": servo.default_damping,
        "control_range": ActuatorSelector().default_range,
        "force_range": ActuatorSelector().default_force_range,
        "types": ActuatorTypeQuery(),
    }
    before = reference.compile_model(queries.values())
    after = backend.compile_model(queries.values())
    assert before.entity_map.actuator_names == after.entity_map.actuator_names
    for key in ("kp", "damping", "control_range", "force_range"):
        torch.testing.assert_close(queries[key].resolve(before, context=key), queries[key].resolve(after, context=key))
    assert queries["types"].resolve(before, context="types") == queries["types"].resolve(after, context="types")
    torch.testing.assert_close(queries["kp"].resolve(after, context="kp"), torch.tensor([7.0]))
    torch.testing.assert_close(queries["damping"].resolve(after, context="damping"), torch.tensor([0.8]))
    # XML remains owned by the import, not replaced with framework actuator declarations.
    assert isinstance(imported_scene.objs.robot.actuators["motors"], RefActuatorCfg)
    write = backend.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))})
    write.buffer("ctrl").copy_(torch.tensor([[0.5, 1, 2], [0.6, 2, 3]]))
    write.execute()
    np.testing.assert_allclose(backend._data.actuator_ctrls, [[0.5, 1, 2], [0.6, 2, 3]])
    backend.step(1)
    np.testing.assert_allclose(backend._data.actuator_ctrls, [[0.5, 1, 2], [0.6, 2, 3]])
    backend.step(1)
    np.testing.assert_allclose(backend._data.actuator_ctrls, [[0.5, 1, 2], [0.6, 2, 3]])


@pytest.mark.integration
@pytest.mark.parametrize(
    "groups,error",
    [
        ({"x": RefActuatorCfg(names=("missing",))}, "unknown name"),
        ({"x": RefActuatorCfg(names=("p_servo_s",))}, "unknown name"),
        ({"x": RefActuatorCfg(patterns=("missing.*",))}, "matches no names"),
        ({"x": RefActuatorCfg(), "y": RefActuatorCfg()}, "overlap"),
    ],
)
def test_imported_collection_rejects_invalid_or_overlapping_selections(imported_scene, groups, error):
    imported_scene.objs.robot.actuators = groups
    with pytest.raises(ValueError, match=error):
        runtime.MotrixSimBackend(imported_scene, SimCfg(), 1)
