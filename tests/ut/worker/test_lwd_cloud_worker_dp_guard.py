# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-DP guard on the cloud Worker's runtime connection builder.

The method is extracted from the real source so the guard under test is the
production code, while heavyweight vLLM/torch imports are replaced by
package placeholders. This keeps the test runnable on a CPU-only host.
"""

from __future__ import annotations

import ast
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/worker/lwd_cloud_model/lwd_cloud_worker.py"
HOST_PACKAGE = "vllm_ascend.distributed.lwd_data_plane.host"
CHANNELS_MODULE = f"{HOST_PACKAGE}.lwd_host_channels"


@dataclass(frozen=True, order=True)
class _ConnectionId:
    edge_id: int
    cloud_id: int
    dp_idx: int


class _HostChannels:
    def __init__(self, *, has_io: bool, has_listener: bool) -> None:
        self._UCX_IOS = {0: object()} if has_io else {}
        self._UCX_LISTENERS = {0: object()} if has_listener else {}
        self.built: list[_ConnectionId] = []
        self.reset: list[_ConnectionId] = []

    def lwd_host_has_io(self) -> bool:
        return bool(self._UCX_IOS)

    def lwd_host_has_listener(self, dp_idx: int) -> bool:
        return bool(self._UCX_LISTENERS)

    def lwd_add_runtime_connection(self, conn: SimpleNamespace) -> bool:
        self.built.append(conn.connection_id)
        return True

    def lwd_reset_peer_connection(self, connection: _ConnectionId) -> None:
        self.reset.append(connection)


def _extract_worker() -> tuple[type, dict]:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LwdCloudWorker")
    method_names = {
        "lwd_build_runtime_connection",
        "lwd_attach_runtime_connection_mqs",
        "lwd_remove_runtime_connection",
        "lwd_reset_peer_connection",
        "drop_connection_early_recv",
        "_init_lwd_early_recv_state",
        "_early_recv_drop_locked",
        "_early_recv_drain_retiring",
        "_lwd_early_recv_loop",
    }
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in method_names]
    smoke = ast.ClassDef(
        name="WorkerSmoke",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                smoke,
            ],
            type_ignores=[],
        )
    )
    namespace: dict = {
        "Any": object,
        "time": __import__("time"),
        "threading": __import__("threading"),
        "lwd_logger": SimpleNamespace(
            info=lambda *args: None,
            error=lambda *args: None,
        ),
        "lwd_observability": SimpleNamespace(enabled=False),
        "torch": SimpleNamespace(npu=SimpleNamespace(set_device=lambda device: None)),
        "_LWD_EARLY_RECV_DEQUEUE_TIMEOUT_S": 0.0,
        "_LWD_EARLY_RECV_ERROR_SLEEP_S": 0.0,
        "_LWD_EARLY_RECV_LOOP_SLEEP_S": 0.001,
        "lwd_get_data_plane": lambda: pytest.fail("unexpected data-plane reset"),
        "_LWD_SHUTDOWN_TIMEOUT_S": 5.0,
        "_LWD_EARLY_RECV_MAX_INFLIGHT": 2,
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["WorkerSmoke"], namespace


WorkerSmoke, _NAMESPACE = _extract_worker()
OWN_DP = _ConnectionId(1, 0, 0)
OTHER_DP = _ConnectionId(1, 0, 1)


def _install_channels(monkeypatch: pytest.MonkeyPatch, channels: _HostChannels) -> None:
    """Satisfy the method's runtime import without loading the UCX stack."""
    for name in (
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.lwd_data_plane",
        HOST_PACKAGE,
    ):
        placeholder = types.ModuleType(name)
        placeholder.__path__ = []
        monkeypatch.setitem(sys.modules, name, placeholder)
    monkeypatch.setitem(sys.modules, CHANNELS_MODULE, channels)
    monkeypatch.setattr(
        sys.modules[HOST_PACKAGE],
        "lwd_host_channels",
        channels,
        raising=False,
    )


def _worker(dp_idx: int) -> object:
    worker = WorkerSmoke()
    worker._lwd_dp_idx = dp_idx
    worker._lwd_connections = ()
    worker._lwd_early_recv_connections = ()
    return worker


def test_other_dp_connection_is_skipped_without_state_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another DP rank's connection is 'not my job': no state extension,
    no serve-pair build, and a None result distinct from a refusal."""
    channels = _HostChannels(has_io=True, has_listener=True)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OTHER_DP))

    assert result is None
    assert worker._lwd_connections == ()
    assert worker._lwd_early_recv_connections == ()
    assert channels.built == []


def test_own_dp_connection_extends_state_on_every_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The owning DP extends state even on a non-endpoint Worker (no
    IO); it returns None rather than building a serve pair."""
    channels = _HostChannels(has_io=False, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is None
    assert worker._lwd_connections == (OWN_DP,)
    assert channels.built == []


def test_own_dp_endpoint_builds_the_serve_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The owning DP with the shared listener still builds normally and
    registers early-recv state — the guard must not reject it."""
    channels = _HostChannels(has_io=True, has_listener=True)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert worker._lwd_connections == (OWN_DP,)
    assert worker._lwd_early_recv_connections == (OWN_DP,)
    assert channels.built == [OWN_DP]


def test_sidecar_endpoint_builds_without_an_engine_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sidecar keeps the listener in the daemon, so IO ownership is the guard."""
    channels = _HostChannels(has_io=True, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert worker._lwd_connections == (OWN_DP,)
    assert worker._lwd_early_recv_connections == (OWN_DP,)
    assert channels.built == [OWN_DP]


def test_listener_only_dynamic_endpoint_builds_its_first_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=False, has_listener=True)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert worker._lwd_early_recv_connections == (OWN_DP,)
    assert channels.built == [OWN_DP]


def test_zero_connection_endpoint_accepts_its_first_runtime_mq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DoneMq:
        def export_handle(self) -> str:
            return "done-handle"

    class _MessageQueue:
        @staticmethod
        def create_from_handle(handle: str, rank: int) -> object:
            assert handle == "hint-handle"
            assert rank == 0
            return "hint-mq"

    for name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.device_communicators",
        "vllm_ascend",
        "vllm_ascend.worker",
        "vllm_ascend.worker.lwd_cloud_model",
    ):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    broadcast = types.ModuleType("vllm.distributed.device_communicators.shm_broadcast")
    broadcast.MessageQueue = _MessageQueue
    pre_recv = types.ModuleType("vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv")
    pre_recv._decode_handle = lambda handle: handle
    pre_recv.create_report_mq = _DoneMq
    monkeypatch.setitem(sys.modules, broadcast.__name__, broadcast)
    monkeypatch.setitem(sys.modules, pre_recv.__name__, pre_recv)
    worker = _worker(dp_idx=0)
    worker._lwd_is_early_recv_endpoint = True
    worker._irecv_hint_mqs = {}
    worker._irecv_done_mqs = {}

    handle = worker.lwd_attach_runtime_connection_mqs(OWN_DP, "hint-handle")

    assert handle == "done-handle"
    assert worker._irecv_hint_mqs == {OWN_DP: "hint-mq"}


def test_runtime_removal_closes_ucx_before_draining_and_closing_mqs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True, has_listener=True)
    events = []

    def remove(connection: _ConnectionId) -> bool:
        events.append("close")
        return True

    channels.lwd_remove_runtime_connection = remove
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)
    worker._lwd_is_early_recv_endpoint = True
    worker._lwd_connections = (OWN_DP,)
    worker._lwd_early_recv_connections = (OWN_DP,)
    worker._init_lwd_early_recv_state()

    def drop_and_drain(connection: _ConnectionId) -> None:
        worker._early_recv_dropping.add(connection)
        __import__("threading").Timer(0.01, worker._early_recv_dropping.discard, args=(connection,)).start()

    worker.drop_connection_early_recv = drop_and_drain
    worker._irecv_hint_mqs = {OWN_DP: types.SimpleNamespace(shutdown=lambda: None)}
    worker._irecv_done_mqs = {OWN_DP: types.SimpleNamespace(shutdown=lambda: None)}
    worker._lwd_up_src_ranks = {OWN_DP: 0}
    worker._lwd_down_next_seqno = {OWN_DP: 0}
    monkeypatch.setitem(
        _NAMESPACE,
        "lwd_get_data_plane",
        lambda: SimpleNamespace(abort_connection=lambda connection, error: events.append("abort")),
    )

    assert worker.lwd_remove_runtime_connection(OWN_DP) is True
    assert events == ["close", "abort"]
    assert worker._lwd_connections == ()
    assert worker._lwd_early_recv_connections == ()


def test_prepare_reset_clears_early_recv_and_data_plane_failure_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True, has_listener=True)
    _install_channels(monkeypatch, channels)
    reset_connections = []
    data_plane = SimpleNamespace(reset_connection=reset_connections.append)
    monkeypatch.setitem(_NAMESPACE, "lwd_get_data_plane", lambda: data_plane)
    worker = _worker(dp_idx=0)
    worker._lwd_early_recv_connections = (OWN_DP,)
    worker._init_lwd_early_recv_state()
    worker._early_recv_failed_connections.add(OWN_DP)
    worker._early_recv_last_delivered[OWN_DP] = 7
    worker._early_recv_report_pending.append((OWN_DP, 7, object()))

    assert worker.lwd_reset_peer_connection(OWN_DP) is True

    assert reset_connections == [OWN_DP]
    assert channels.reset == [OWN_DP]
    assert worker._early_recv_failed_connections == set()
    assert worker._early_recv_dropping == {OWN_DP}
    assert worker._early_recv_last_delivered == {}
    assert worker._early_recv_report_pending == []


def test_prepare_reset_does_not_mutate_non_endpoint_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=False, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)
    worker._init_lwd_early_recv_state()
    worker._early_recv_failed_connections.add(OWN_DP)

    assert worker.lwd_reset_peer_connection(OWN_DP) is None

    assert worker._early_recv_failed_connections == {OWN_DP}
    assert channels.reset == []


def test_runtime_removal_closes_ucx_to_unblock_early_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True, has_listener=True)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)
    worker._lwd_is_early_recv_endpoint = True
    worker._lwd_connections = (OWN_DP,)
    worker._lwd_early_recv_connections = (OWN_DP,)
    worker._init_lwd_early_recv_state()
    worker._lwd_early_recv_thread = SimpleNamespace(is_alive=lambda: False)
    worker._early_recv_dropping.add(OWN_DP)
    worker._irecv_hint_mqs = {OWN_DP: types.SimpleNamespace(shutdown=lambda: None)}
    worker._irecv_done_mqs = {OWN_DP: types.SimpleNamespace(shutdown=lambda: None)}
    worker._lwd_up_src_ranks = {OWN_DP: 0}
    worker._lwd_down_next_seqno = {OWN_DP: 0}
    events = []

    def close_and_cancel_receives(connection: _ConnectionId) -> bool:
        events.append("close")
        return True

    def drain_retiring() -> None:
        events.append("drain")
        if events.count("drain") == 2:
            worker._early_recv_dropping.discard(OWN_DP)

    worker._early_recv_drain_retiring = drain_retiring
    channels.lwd_remove_runtime_connection = close_and_cancel_receives
    monkeypatch.setitem(
        _NAMESPACE,
        "lwd_get_data_plane",
        lambda: SimpleNamespace(abort_connection=lambda connection, error: events.append("abort")),
    )

    assert worker.lwd_remove_runtime_connection(OWN_DP, timeout_s=0.01) is True
    assert events == ["close", "abort", "drain", "drain"]
    assert worker._lwd_connections == ()


def test_dynamic_all_failed_connections_do_not_kill_early_recv_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _worker(dp_idx=0)
    worker._lwd_dynamic_membership = True
    worker._init_lwd_early_recv_state()
    worker.device = 0
    worker.rank = 0
    worker._irecv_hint_mqs = {OWN_DP: object()}
    worker._early_recv_failed_connections.add(OWN_DP)
    worker._report_irecv_completions = lambda: None
    events = []
    worker._lwd_flush_pending_reports = lambda: events.append("flush")

    class _Clock:
        @staticmethod
        def sleep(timeout_s: float) -> None:
            events.append("sleep")
            worker._lwd_early_recv_stop.set()

    monkeypatch.setitem(_NAMESPACE, "time", _Clock)

    worker._lwd_early_recv_loop()

    assert events == ["sleep"]
