# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core.array.env import EnvObs
from motrix_env_core.manager.observations import (
    ObservationGroupEntry,
    ObservationManager,
    ObservationTermEntry,
)
from motrix_env_core.manager.resolver import ObservationTermCall


def _unused_observe() -> None:
    pass


@pytest.mark.parametrize("history_length", [0, 1, 3])
def test_observation_manager_owns_commit_reset_and_preview(history_length: int) -> None:
    term = ObservationTermEntry(
        "state", ObservationTermCall(_unused_observe, (), group="policy", name="state"), 2, history_length
    )
    manager = ObservationManager({"policy": ObservationGroupEntry("policy", (term,), 2)}, 2)
    history_length = max(1, history_length)
    source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    evaluations = 0

    def observe(outputs: EnvObs) -> None:
        nonlocal evaluations
        evaluations += 1
        outputs.policy.copy_(source)

    publisher = manager.group_publisher("policy")

    def publish(outputs: EnvObs, reset_mask: torch.Tensor) -> None:
        values = source.split(tuple(term.size for term in manager.groups["policy"].terms), dim=-1)
        publisher(values, outputs.policy, reset_mask)
        reset_mask.fill_(False)

    manager.bind_observe_kernel(observe, publish_kernel=publish)
    initial = manager.observation
    manager.publish_reset(torch.arange(2))
    expected = source[:, None].expand(-1, history_length, -1).clone()
    torch.testing.assert_close(initial.policy.reshape(2, history_length, 2), expected)
    assert evaluations == 1
    source.add_(10)
    preview = manager.preview(torch.tensor([1]))
    torch.testing.assert_close(preview.obs.policy.reshape(1, history_length, 2)[:, -1], source[[1]])
    torch.testing.assert_close(initial.policy.reshape(2, history_length, 2), expected)
    saved = preview.obs.policy.clone()
    output = manager.begin_step()
    manager.reset(torch.tensor([0]))
    manager.commit()
    expected = torch.cat((expected[:, 1:], source[:, None]), dim=1)
    expected[0] = source[0].expand(history_length, -1)
    torch.testing.assert_close(output.policy.reshape(2, history_length, 2), expected)
    # The previous borrowed output survives the next control step; previews
    # remain owned even after their scratch and normal slots are reused.
    if history_length > 1:
        torch.testing.assert_close(initial.policy[:, -2:], source - 10)
    source.add_(10)
    manager.preview(torch.tensor([1]))
    manager.begin_step()
    manager.commit()
    torch.testing.assert_close(preview.obs.policy, saved)


@pytest.mark.parametrize("history_length", [1, 3])
def test_uniform_unflattened_terms_publish_chronological_frames(history_length: int) -> None:
    terms = (
        ObservationTermEntry(
            "position",
            ObservationTermCall(_unused_observe, (), group="policy", name="position"),
            2,
            history_length,
            False,
        ),
        ObservationTermEntry(
            "velocity",
            ObservationTermCall(_unused_observe, (), group="policy", name="velocity"),
            1,
            history_length,
            False,
        ),
    )
    group = ObservationGroupEntry("policy", terms, 3)
    manager = ObservationManager({"policy": group}, 2)
    spec = manager.spec.policy
    assert spec.frame_space.shape == (3,)
    assert spec.history_length == history_length
    assert spec.space.shape == (history_length, 3)
    source = torch.tensor([[1.0, 2.0, 100.0], [3.0, 4.0, 200.0]])

    def observe(outputs: EnvObs) -> None:
        outputs.policy.copy_(source)

    publisher = manager.group_publisher("policy")

    def publish(outputs: EnvObs, reset_mask: torch.Tensor) -> None:
        values = source.split(tuple(term.size for term in manager.groups["policy"].terms), dim=-1)
        publisher(values, outputs.policy, reset_mask)
        reset_mask.fill_(False)

    manager.bind_observe_kernel(observe, publish_kernel=publish)
    manager.publish_reset(torch.arange(2))
    expected = source[:, None].expand(-1, history_length, -1).clone()
    initial = manager.observation.policy
    torch.testing.assert_close(initial, expected)
    source.add_(10)
    preview = manager.preview(torch.tensor([1]))
    endpoint = torch.cat((expected[[1], 1:], source[[1], None]), dim=1)
    torch.testing.assert_close(preview.obs.policy, endpoint)
    torch.testing.assert_close(initial, expected)
    manager.begin_step()
    manager.reset(torch.tensor([0]))
    manager.commit()
    expected = torch.cat((expected[:, 1:], source[:, None]), dim=1)
    expected[0] = source[0].expand(history_length, -1)
    torch.testing.assert_close(manager.observation.policy, expected)
    # Flattening at the policy boundary retains complete frames, not term blocks.
    torch.testing.assert_close(manager.observation.policy.flatten(1), expected.flatten(1))
    held = manager.observation.policy.clone()
    saved_preview = preview.obs.policy.clone()
    source.add_(10)
    manager.publish_reset(torch.tensor([1]))
    torch.testing.assert_close(manager.observation.policy[0], held[0])
    torch.testing.assert_close(manager.observation.policy[1], source[1].expand(history_length, -1))
    manager.begin_step()
    manager.commit()
    torch.testing.assert_close(preview.obs.policy, saved_preview)
