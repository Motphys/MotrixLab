# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""View per-environment primitive size randomization without changing inertia.

Run the built-in blue box / orange capsule scene::

    python examples/geom_size_randomization.py

Or supply an MJCF scene and named primitives::

    python examples/geom_size_randomization.py scene.xml cube finger --num-envs 4

Environment 0 retains nominal sizes as a reference. Other environments sample
one scale per geom every two seconds. Dimensions always scale model defaults,
not the last randomized dimensions. The viewer stays at the initial pose so
motion cannot obscure size differences. Close the viewer or press Ctrl+C to
exit. Use --headless to sample once and print dimensions without a window.
"""

import argparse
import math
import time
from pathlib import Path

import torch

from motrix_env_core.config.scene.base import SceneCfg, SystemCameraCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import RenderConfig
from motrix_env_core.sim.model import GeomSpecsQuery
from motrix_env_core.sim.registry import get_sim_backend_type
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.write import GeomSizeWrite

DEFAULT_SCENE = Path(__file__).with_name("assets") / "geom_size_scene.xml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, nargs="?", default=DEFAULT_SCENE)
    parser.add_argument("geoms", nargs="*")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--scale-min", type=float, default=0.85)
    parser.add_argument("--scale-max", type=float, default=1.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--spacing", type=float, default=2.0)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.num_envs <= 0 or not 0 < args.scale_min <= args.scale_max < float("inf"):
        parser.error("Require num-envs > 0 and finite 0 < scale-min <= scale-max")
    if any(not math.isfinite(value) or value <= 0 for value in (args.interval, args.spacing)):
        parser.error("Require finite positive interval and spacing")
    if not args.geoms and args.scene != DEFAULT_SCENE:
        parser.error("Supply geom names when using a custom scene")

    torch.manual_seed(args.seed)
    scene = SceneCfg(
        file=args.scene,
        system_camera=SystemCameraCfg(
            distance=max(4.0, math.ceil(math.sqrt(args.num_envs)) * args.spacing * 1.6),
            elevation=-30.0,
            azimuth=90.0,
        ),
    )
    names = tuple(args.geoms) if args.geoms else ("cube", "finger")
    render_config = RenderConfig()
    backend = get_sim_backend_type("motrixsim")(scene, SimCfg(), args.num_envs, render=render_config)
    geom_specs_query = GeomSpecsQuery(selection=GeomSelector(entity=None, names=names))
    model = backend.compile_model((geom_specs_query,))
    geom_specs = geom_specs_query.resolve(model, context="geom size randomization")
    nominal = torch.tensor([geom_specs[name].size for name in names])
    program = backend.compile_writes({"size": GeomSizeWrite(selection=GeomSelector(entity=None, names=names))})
    scales = torch.empty(args.num_envs, len(names), 1)

    def resample() -> None:
        scales.uniform_(args.scale_min, args.scale_max)
        scales[0] = 1.0
        program.buffer("size").copy_(nominal * scales)
        program.execute()
        print("Scales (rows = environments; row 0 = nominal):\n", scales.squeeze(-1))

    print("Geom order:", names)
    resample()
    if args.headless:
        print("Sizes (env, geom, component):\n", program.buffer("size"))
        return

    renderer = backend.create_renderer(render_config, num_envs=args.num_envs, render_spacing=args.spacing)
    print("Environment 0 at grid origin is the nominal reference; other cells resample periodically.")
    print("Close the viewer or press Ctrl+C to exit.")
    try:
        next_sample = time.monotonic() + args.interval
        while not renderer.is_closed:
            now = time.monotonic()
            if now >= next_sample:
                resample()
                next_sample = now + args.interval
            renderer.render()
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        pass
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
