# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Model-only reference inputs preserve named link and terrain semantics."""

import math
from types import SimpleNamespace

import pytest
import torch

from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.runtime import _collect_model_queries
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import InitialLinkQuaternionQuery, SimModel, TerrainHeightQuery
from motrix_env_core.sim.read import SitePositionQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup
from motrix_envs.locomotion.humanoid.mdp.rewards import feet_phase_reward, penalty_feet_ori_reward


def test_feet_orientation_penalty_uses_declared_initial_quaternions_in_link_order() -> None:
    half = math.sqrt(0.5)
    quats = torch.tensor([[0.0, 0.0, 0.0, 1.0], [half, 0.0, 0.0, half]], dtype=torch.float64)
    selection = LinkSelector(names=("right", "left"))
    declaration = InitialLinkQuaternionQuery(selection=selection)
    model = SimModel(
        entity_map=SceneEntityMap(entities={"robot": EntityNames(links={"left": "left", "right": "right"})}),
        query_values={declaration: quats.flip(0)},
    )
    initial = declaration.resolve(model, context="feet")
    ctx = SimpleNamespace(commands={"walk": SimpleNamespace(penalty_scale=torch.ones(1))})
    # Matching the declared initial orientation incurs no penalty. Swapping
    # the feet changes the reference frame and must not silently reorder it.
    current = quats.flip(0).unsqueeze(0)
    torch.testing.assert_close(penalty_feet_ori_reward(ctx, initial, current), quats.new_zeros(1))
    assert penalty_feet_ori_reward(ctx, initial, quats.unsqueeze(0)).item() > 0.0
    assert initial.dtype == quats.dtype
    assert initial.device == quats.device


def test_ground_grid_flat_height_and_shared_rough_metadata() -> None:
    floor = HeightFieldGrid(
        torch.zeros(1, 1, dtype=torch.float64), torch.zeros(2), torch.ones(2), torch.zeros(1), 0.75, False
    )
    flat_model = SimModel(
        entity_map=SceneEntityMap(),
        query_values={TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")): floor},
    )
    declaration = TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor"))
    flat = declaration.resolve(flat_model, context="terrain")
    xy = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    torch.testing.assert_close(heightfield_lookup(flat, xy, xy), torch.full_like(xy, 0.75))
    assert not flat.enabled

    rough = HeightFieldGrid(
        heights=torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64),
        origin=torch.zeros(2, dtype=torch.float64),
        spacing=torch.ones(2, dtype=torch.float64),
        z0=torch.zeros(1, dtype=torch.float64),
        constant=0.0,
        enabled=True,
    )
    rough_model = SimModel(
        entity_map=SceneEntityMap(),
        query_values={TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")): rough},
    )
    rough_declaration = TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor"))
    assert rough_declaration.resolve(rough_model, context="reset") is rough
    assert rough_declaration.resolve(rough_model, context="reward") is rough


def test_feet_phase_reward_declares_terrain_without_reset_dependencies() -> None:
    cfg = ManagerBasedRLEnvCfg(
        rewards={
            "feet_phase": FuncRewardCfg(
                func=feet_phase_reward,
                params={
                    "swing_height": 0.09,
                    "feet_phase_sigma": 0.008,
                    "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")),
                    "sole_l": SitePositionQuery(selection=SiteSelector(entity=None, names=("left",))),
                    "sole_r": SitePositionQuery(selection=SiteSelector(entity=None, names=("right",))),
                },
                weight=1.0,
            )
        }
    )

    # Functional params are the source of truth, including changes made after construction.
    reward = cfg.rewards["feet_phase"]
    reward.params["heightfield"] = TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain"))
    cfg.rewards["same_terrain"] = FuncRewardCfg(
        func=feet_phase_reward,
        params={
            "swing_height": 0.09,
            "feet_phase_sigma": 0.008,
            "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain")),
            "sole_l": SitePositionQuery(selection=SiteSelector(entity=None, names=("left",))),
            "sole_r": SitePositionQuery(selection=SiteSelector(entity=None, names=("right",))),
        },
        weight=1.0,
    )
    queries = _collect_model_queries(cfg, {})
    assert queries.count(TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain"))) == 1

    # The declared grid remains valid kernel data when the numerical term is bound.
    model = SimModel(
        entity_map=SceneEntityMap(),
        query_values={
            TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain")): HeightFieldGrid(
                torch.zeros(1, 1, dtype=torch.float64), torch.zeros(2), torch.ones(2), torch.zeros(1), 0.75, False
            )
        },
    )
    grid = reward.params["heightfield"].resolve(model, context="feet reward")
    term = reward(BuildContext(cfg=cfg, actions={}, commands={}, model=model, num_envs=1, seed=0))
    resolver = RLManagerTermResolver(
        {reward.params["sole_l"]: "left", reward.params["sole_r"]: "right"},
        sim_model_params={reward.params["heightfield"]: grid},
    )
    resolver.resolve_reward("feet_phase", term)


@pytest.mark.parametrize("num_envs", [1, 3])
def test_feet_phase_reward_consumes_single_site_axis_per_environment(num_envs: int) -> None:
    grid = HeightFieldGrid(
        torch.zeros(1, 1, dtype=torch.float64), torch.zeros(2), torch.ones(2), torch.zeros(1), 0.0, False
    )
    phase = torch.zeros(num_envs, 2)
    ctx = SimpleNamespace(commands={"walk": SimpleNamespace(phase=phase)})
    sole_l = torch.zeros(num_envs, 1, 3)
    sole_r = torch.zeros_like(sole_l)
    sole_l[:, 0, 2] = torch.linspace(0.0, 0.1, num_envs)
    result = feet_phase_reward(ctx, 0.09, 0.008, grid, sole_l, sole_r)
    assert result.shape == (num_envs,)
    for row in range(num_envs):
        single_ctx = SimpleNamespace(commands={"walk": SimpleNamespace(phase=phase[row : row + 1])})
        single = feet_phase_reward(single_ctx, 0.09, 0.008, grid, sole_l[row : row + 1], sole_r[row : row + 1])
        torch.testing.assert_close(result[row : row + 1], single)


def test_ground_grid_missing_metadata_identifies_consuming_term() -> None:
    model = SimModel(entity_map=SceneEntityMap(), query_values={})
    with pytest.raises(KeyError, match="feet reward.*floor"):
        TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")).resolve(model, context="feet reward")
