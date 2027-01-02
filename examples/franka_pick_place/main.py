# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Run with python -m examples.franka_pick_place.main from the repository root."""

import argparse
import time
from contextlib import ExitStack

import torch

from examples.franka_pick_place.controller import PickPlaceController
from examples.franka_pick_place.env_cfg import make_cfg
from motrix_env_core.control import ControlLoop
from motrix_env_core.manager.env import ManagerBasedEnv
from motrix_env_core.sim.backend import RenderConfig, SimRenderer


@torch.no_grad()
def run(loop: ControlLoop, controller: PickPlaceController, viewer: SimRenderer | None) -> None:
    loop.reset()
    dt = loop.env.cfg.ctrl_dt
    min_gap = float("inf")
    stable = 0
    peak = 0.0
    for _ in range(round(30 / dt)):
        started = time.monotonic()
        obs = loop.step()
        if obs["ball_wall"].any() or obs["hand_wall"].any():
            raise RuntimeError("Ball or gripper hit the divider")
        gap, error, speed = obs["placement"][0].tolist()
        min_gap = min(min_gap, gap)
        if gap < 0.005:
            raise RuntimeError(f"Insufficient ball clearance at the divider ({gap * 1000:.2f} mm)")
        peak = max(peak, obs["ball"][0, 2].item())
        if viewer is not None:
            if not viewer.render():
                return
            time.sleep(max(0.0, dt - (time.monotonic() - started)))
        if controller.finished:
            stable = stable + 1 if error < 0.02 and speed < 0.01 else 0
            if stable * dt >= 0.5:
                print(
                    f"Placed ball. Peak height {peak:.3f} m, minimum clearance {min_gap * 1000:.2f} mm, "
                    f"final error {error * 1000:.2f} mm, speed {speed:.4f} m/s."
                )
                return
    raise RuntimeError("Timed out before stable placement")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", choices=("keyframes", "motrixsim"), default="keyframes")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    env = ManagerBasedEnv(make_cfg(), backend="motrixsim", num_envs=1)
    with env.device_context(), ExitStack() as stack:
        planner = None
        if args.planner == "motrixsim":
            from motrix_control_motrixsim.planning import MotrixSimMotionPlanner
            from motrix_env_motrixsim.runtime import MotrixSimBackend

            backend = env.sim
            if not isinstance(backend, MotrixSimBackend):
                raise TypeError("Native planning requires the MotrixSim CPU backend")
            planner = MotrixSimMotionPlanner(
                backend,
                robot="robot",
                end_link="hand",
                gripper_links=("left_finger", "right_finger", "hand"),
                tool_offset=(0, 0, 0.103, 0, 0, 0, 1),
                # Deterministic search for this scene, with clearance for tracking error.
                seed=87,
                max_velocity=0.75,
            )
        controller = PickPlaceController(env.cfg.ctrl_dt, planner)
        loop = ControlLoop(env, controller, control_groups=controller.groups)
        viewer = None
        if args.view:
            viewer = env.create_renderer(RenderConfig())
            stack.callback(viewer.close)
        run(loop, controller, viewer)


if __name__ == "__main__":
    main()
