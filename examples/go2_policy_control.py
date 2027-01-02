# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Drive Go2 in the MotrixSim viewer with a trained ONNX policy.

    python examples/go2_policy_control.py

Hold W/S to walk, A/D to strafe and Q/E to turn. Release to stand.
R resets the robot, F toggles camera tracking and Esc exits.
"""

import time
from contextlib import closing
from pathlib import Path

import torch

from motrix_deploy.artifact import read_artifact
from motrix_deploy.policy.torch_adapter import load_onnx_inference
from motrix_deploy_tasks.tasks.go2_walk import Go2WalkTaskSpec
from motrix_env_core.control import ControlLoop
from motrix_env_core.controller import PolicyController
from motrix_env_core.input.bindings import KeyboardPlanarVelocityBinding
from motrix_env_core.manager.env import ManagerBasedEnv
from motrix_env_core.sim.backend import RenderConfig, SimRenderer
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_motrixsim_common.renderer import MotrixSimRenderer
from motrix_envs.locomotion.quadruped.walk.go2 import make_go2_control_cfg

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts/go2-walk-flat.deploy"


def main() -> None:
    artifact = read_artifact(ARTIFACT)
    task = artifact.manifest.task
    if not isinstance(task, Go2WalkTaskSpec):
        raise ValueError("Expected a Go2 walking artifact")

    env = ManagerBasedEnv(make_go2_control_cfg(), num_envs=1, backend="motrixsim")
    controller = PolicyController(infer=load_onnx_inference(artifact))
    loop = ControlLoop(env, controller, control_groups=("policy",))

    with env.device_context():
        with closing(env.create_renderer(RenderConfig())) as viewer:
            drive(loop, viewer, task.termination_min_up_z)


def drive(loop: ControlLoop, viewer: SimRenderer, min_up_z: float) -> None:
    if not isinstance(viewer, MotrixSimRenderer) or viewer.keyboard is None:
        raise RuntimeError("This example requires an interactive MotrixSim viewer")
    keyboard = viewer.keyboard
    binding = KeyboardPlanarVelocityBinding(keyboard, command_lower=(-0.5, -0.4, -0.8), command_upper=(0.5, 0.4, 0.8))
    obs = loop.reset()
    command = loop.env.command_terms["velocity"].command
    camera = loop.env.sim.compile_reads({"base": LinkSelector(names="base").position})
    follow = True
    report_at = 0.0
    deadline = time.monotonic()
    print("W/S walk   A/D strafe   Q/E turn   R reset   F follow camera   Esc quit", flush=True)

    while viewer.render():
        request = binding.read_command()
        if keyboard.is_key_down("esc"):
            break
        if keyboard.is_key_down("f"):
            follow = not follow
        if keyboard.is_key_down("r"):
            obs = loop.reset()

        # The keyboard request enters the next policy observation. Keep the target used for this action.
        target = obs["target"][0].clone()
        command.copy_(request.values)
        obs = loop.step()
        velocity, gyro, up = obs["truth"][0].split(3)
        if up[2].item() <= min_up_z:
            print("\nGo2 fell. Resetting.", flush=True)
            obs = loop.reset()
        elif time.monotonic() >= report_at:
            print_metrics(target, velocity, gyro)
            report_at = time.monotonic() + 0.25

        if follow:
            camera.execute()
            x, y, _ = camera["base"][0].tolist()
            viewer.set_camera_target((x, y, 0.3))

        now = time.monotonic()
        deadline = max(deadline + loop.env.cfg.ctrl_dt, now)
        time.sleep(deadline - now)
    print()


def print_metrics(target: torch.Tensor, velocity: torch.Tensor, gyro: torch.Tensor) -> None:
    vx, vy, _ = velocity.tolist()
    yaw = gyro[2].item()
    tx, ty, turn = target.tolist()
    error = torch.linalg.vector_norm(target[:2] - velocity[:2]).item()
    print(
        f"\rVelocity {vx:+.2f} {vy:+.2f} m/s  {yaw:+.2f} rad/s   "
        f"Target {tx:+.2f} {ty:+.2f} m/s  {turn:+.2f} rad/s   XY error {error:.2f} m/s",
        end="",
        flush=True,
    )


if __name__ == "__main__":
    main()
