# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import itertools
import queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from motrix_rl_builtin.fastsac.async_impl import worker


@pytest.mark.parametrize("resume_step", [0, 10])
@pytest.mark.parametrize("update_total", [2.0, None])
def test_learner_reports_initial_and_first_update_without_shifting_aligned_windows(
    tmp_path, monkeypatch, resume_step, update_total
):
    control = SimpleNamespace(collector_steps=resume_step, stop=False)
    control.set_stop = lambda: setattr(control, "stop", True)
    agent = SimpleNamespace(
        cfg=SimpleNamespace(learning_starts=0),
        rb=SimpleNamespace(num_stored=1, buffer_size=8),
        num_envs=1,
        window_metrics=SimpleNamespace(stats_and_reset=lambda: {"loss": 1.0}),
        state_dict=lambda: {},
        _last_update_timing_ms={},
    )
    observed_steps = []

    class Learner:
        def __init__(self, agent, cfg, endpoints, control, ddp_rank):
            self.agent = agent
            self.update_idx = 0
            self._last_publish_ms = 3.0

        def publish_weights(self):
            pass

        def drain(self):
            control.collector_steps += 1
            return int(control.collector_steps % 2 == 0)

        def maybe_train(self, step):
            if step < resume_step + 2:
                return False
            self.update_idx += 1
            self.agent._last_update_timing_ms = {} if update_total is None else {"total": update_total}
            if step % 2 == 0:
                self.agent._last_update_timing_ms["actor"] = 8.0
            return True

        def wait_ingest(self):
            pass

    class PayloadQueue(queue.Queue):
        def put_nowait(self, payload):
            # Progress increments during drain; the payload describes the loop's input step.
            observed_steps.append(control.collector_steps - 1)
            super().put_nowait(payload)

    monkeypatch.setattr(worker, "Learner", Learner)
    monkeypatch.setattr(worker, "build_agent", lambda *args, **kwargs: agent)
    monkeypatch.setattr(worker, "pin_worker_cpus", lambda *args: None)
    monkeypatch.setattr(worker, "resolve_worker_cpus", lambda *args: None)
    monkeypatch.setattr(worker, "_install_graceful_sigint", lambda control: None)
    ticks = itertools.count()
    monkeypatch.setattr(
        worker,
        "time",
        SimpleNamespace(
            perf_counter=lambda: next(ticks) / 1000, monotonic=lambda: next(ticks) / 1000, sleep=lambda _: None
        ),
    )
    monkeypatch.setattr(torch, "save", lambda *args: None)
    monkeypatch.setattr(worker.checkpoints, "record_checkpoint_artifact", lambda *args, **kwargs: None)
    handshake = SimpleNamespace(report_ready=lambda *args: None, wait_for_start=lambda control: None)
    payloads = PayloadQueue()
    ring = Mock()
    ring.size.return_value = 0
    worker.LearnerWorker(
        cfg=SimpleNamespace(
            device="cpu", trainer=SimpleNamespace(async_options=SimpleNamespace(learner_cpu_cores=None, idle_sleep_s=0))
        ),
        num_envs=1,
        dims=(1, 1, 1),
        action_scale=torch.ones(1),
        action_bias=torch.zeros(1),
        rings=[],
        weights=[],
        control=control,
        num_iterations=resume_step + 7,
        logging_interval=5,
        save_interval=0,
        run_dir=str(tmp_path),
        checkpoint_dir=str(tmp_path),
        checkpoint_format="pt",
        resume_from=None,
        learner_device=torch.device("cpu"),
        handshake=handshake,
        all_rings=[ring],
        weight_ipc=[],
        collector_ids=[],
        learner_data_queue=payloads,
    ).run()
    assert observed_steps == [resume_step, resume_step + 2, resume_step + 5, resume_step + 6]
    # Sampling shared cursors is restricted to emitted windows, never every loop.
    assert ring.size.call_count == len(observed_steps)
    first, first_update, aligned = [payloads.get_nowait() for _ in range(3)]
    assert not first["training_started"] and first["learn_ms"] == 0.0
    assert first_update["training_started"] and first_update["metrics"] == {"loss": 1.0}
    # Sparse actor timings count only actual actor samples, not every train/drain call.
    timings = aligned["learner_timing"]
    assert isinstance(timings, tuple)
    assert [node.name for node in timings] == ["drain", "update"]
    update = timings[-1]
    assert update.duration_ms == (None if update_total is None else update_total + 3.0)
    assert [node.name for node in update.children] == ["actor", "publish"]
    assert [node.duration_ms for node in update.children] == pytest.approx([8.0, 3.0])
    assert aligned["learn_ms"] == pytest.approx(1.0)
    final = payloads.get_nowait()
    assert final["training_started"]
    assert final["updates"] > aligned["updates"]
    assert final["metrics"] == {"loss": 1.0}


@pytest.mark.parametrize("failure_point", ["startup", "collector_close"])
def test_collector_failure_stops_peers_and_closes_environment(monkeypatch, failure_point):
    env = Mock()
    collector = Mock()
    if failure_point == "startup":
        collector.warmup_inference.side_effect = RuntimeError("startup failed")
    else:
        collector.close.side_effect = RuntimeError("collector_close failed")
    control = Mock()
    control.stop = True
    monkeypatch.setattr(worker, "build_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(worker, "Collector", lambda *args, **kwargs: collector)
    monkeypatch.setattr(worker, "weight_receiver_for", lambda *args: Mock())
    monkeypatch.setattr(worker, "pin_worker_cpus", lambda *args: None)
    monkeypatch.setattr(worker, "resolve_worker_cpus", lambda *args: set())
    monkeypatch.setattr(worker, "_install_graceful_sigint", lambda control: None)
    task = worker.CollectorWorker(
        env_spec=Mock(),
        cfg=SimpleNamespace(trainer=SimpleNamespace(async_options=SimpleNamespace(collector_cpu_cores=None))),
        num_envs=1,
        dims=(1, 1, 1),
        action_scale=torch.ones(1),
        action_bias=torch.zeros(1),
        ring=Mock(),
        weights=Mock(),
        control=control,
        collector_data_queue=queue.Queue(),
        num_iterations=1,
        logging_interval=1,
        is_resume=False,
        seed=7,
        handshake=Mock(),
        collector_device=torch.device("cpu"),
    )

    with pytest.raises(RuntimeError, match=failure_point):
        task.run()

    control.set_stop.assert_called_once_with()
    collector.close.assert_called_once_with()
    env.close.assert_called_once_with()
