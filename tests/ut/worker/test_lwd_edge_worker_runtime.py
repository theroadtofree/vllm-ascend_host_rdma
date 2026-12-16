# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only contract for runtime Host connections on the Ascend edge Worker."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/lwd_edge_model/lwd_edge_worker.py"


@dataclass(frozen=True)
class _ConnectionId:
    edge_id: str
    cloud_id: str
    dp_idx: int


class _HostChannels:
    def __init__(self, has_io: bool) -> None:
        self.has_io = has_io
        self.built: list[SimpleNamespace] = []
        self.waited: list[tuple[_ConnectionId, float]] = []

    def lwd_host_has_io(self) -> bool:
        return self.has_io

    def lwd_add_runtime_connection(self, conn: SimpleNamespace) -> bool:
        self.built.append(conn)
        self.has_io = True
        return True

    def lwd_wait_runtime_connection(self, connection_id: _ConnectionId, timeout_s: float) -> bool:
        self.waited.append((connection_id, timeout_s))
        return True


def _extract_worker(tp_rank: int) -> type:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LwdEdgeWorker")
    method_names = {
        "lwd_build_runtime_connection",
        "lwd_wait_runtime_connection",
        "lwd_remove_runtime_connection",
    }
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in method_names]
    smoke = ast.ClassDef("WorkerSmoke", [], [], methods, [])
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom("__future__", [ast.alias("annotations")], 0),
                smoke,
            ],
            type_ignores=[],
        )
    )
    namespace = {"get_tensor_model_parallel_rank": lambda: tp_rank}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["WorkerSmoke"]


def _install_channels(monkeypatch: pytest.MonkeyPatch, channels: _HostChannels) -> None:
    for name in (
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.lwd_data_plane",
        "vllm_ascend.distributed.lwd_data_plane.host",
    ):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    name = "vllm_ascend.distributed.lwd_data_plane.host.lwd_host_channels"
    monkeypatch.setitem(sys.modules, name, channels)
    monkeypatch.setattr(
        sys.modules["vllm_ascend.distributed.lwd_data_plane.host"],
        "lwd_host_channels",
        channels,
        raising=False,
    )


def test_only_tp0_builds_first_dynamic_connection_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=False)
    _install_channels(monkeypatch, channels)
    conn = SimpleNamespace(connection_id=_ConnectionId("edge-a", "cloud-a", 0))

    assert _extract_worker(tp_rank=1)().lwd_build_runtime_connection(conn) is None
    worker = _extract_worker(tp_rank=0)()
    worker.comm_service = SimpleNamespace(reset_connection=lambda connection: None)
    assert worker.lwd_build_runtime_connection(conn) is True
    assert channels.built == [conn]


def test_only_tp0_waits_for_both_host_directions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True)
    _install_channels(monkeypatch, channels)
    connection_id = _ConnectionId("edge-a", "cloud-a", 0)

    assert _extract_worker(tp_rank=1)().lwd_wait_runtime_connection(connection_id, 3) is None
    assert _extract_worker(tp_rank=0)().lwd_wait_runtime_connection(connection_id, 3) is True
    assert channels.waited == [(connection_id, 3)]


def _extract_cloud_worker() -> type:
    source = SOURCE.parents[1] / "lwd_cloud_model/lwd_cloud_worker.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LwdCloudWorker")
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "lwd_wait_runtime_connection"
    )
    smoke = ast.ClassDef("CloudWorkerSmoke", [], [], [method], [])
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom("__future__", [ast.alias("annotations")], 0),
                smoke,
            ],
            type_ignores=[],
        )
    )
    namespace = {"ConnectionId": _ConnectionId}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["CloudWorkerSmoke"]


def test_cloud_waits_only_on_its_own_host_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True)
    _install_channels(monkeypatch, channels)
    connection_id = _ConnectionId("edge-a", "cloud-a", 0)
    worker = _extract_cloud_worker()()
    worker._lwd_dp_idx = 0
    worker._lwd_is_early_recv_endpoint = True

    assert worker.lwd_wait_runtime_connection(connection_id, 3) is True
    assert worker.lwd_wait_runtime_connection(_ConnectionId("edge-a", "cloud-a", 1), 3) is None
    assert channels.waited == [(connection_id, 3)]


def test_replacement_drops_cached_queues_and_resets_the_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True)
    channels.removed = []

    def remove(connection_id: _ConnectionId) -> bool:
        channels.removed.append(connection_id)
        return True

    channels.lwd_remove_runtime_connection = remove
    _install_channels(monkeypatch, channels)
    worker = _extract_worker(tp_rank=0)()
    events = []
    worker.comm_service = SimpleNamespace(
        reset_connection=lambda connection: events.append(("reset", connection)),
        abort_connection=lambda connection, error: events.append(("abort", connection)),
    )
    conn = SimpleNamespace(connection_id=_ConnectionId("edge-a", "cloud-a", 0))

    assert worker.lwd_remove_runtime_connection(conn.connection_id) is True
    assert worker.lwd_build_runtime_connection(conn) is True

    assert channels.removed == [conn.connection_id]
    assert events == [
        ("abort", conn.connection_id),
        ("reset", conn.connection_id),
    ]


def test_host_compat_forwards_current_and_future_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.lwd",
        "vllm.distributed.lwd.host",
    ):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    upstream = types.ModuleType("vllm.distributed.lwd.host.lwd_host_channels")
    for name in (
        "LWD_SUBMIT_WAIT_READY_S",
        "lwd_add_runtime_connection",
        "lwd_data_plane_comm",
        "lwd_data_plane_is_host",
        "lwd_destroy_host_channels",
        "lwd_get_host_io",
        "lwd_host_channels_initialized",
        "lwd_host_has_io",
        "lwd_init_host_channels",
        "lwd_reset_peer_connection",
        "lwd_set_peer_restart_handler",
        "lwd_warm_up_host_channels",
        "lwd_host_has_listener",
        "lwd_wait_runtime_connection",
        "lwd_future_host_api",
    ):
        setattr(upstream, name, object())
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/lwd_data_plane/host/lwd_host_channels.py"
    spec = importlib.util.spec_from_file_location("lwd_host_compat_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.lwd_host_has_listener is upstream.lwd_host_has_listener
    assert module.lwd_wait_runtime_connection is upstream.lwd_wait_runtime_connection
    assert module.lwd_future_host_api is upstream.lwd_future_host_api
    assert {
        "lwd_host_has_listener",
        "lwd_wait_runtime_connection",
        "lwd_future_host_api",
    } <= set(module.__all__)
