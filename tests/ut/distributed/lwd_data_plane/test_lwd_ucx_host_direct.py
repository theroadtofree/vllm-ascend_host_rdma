# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Host-direct staged receives: wire bytes -> pinned request buffers.

Covers the three layers of ``LWD_UCX_HOST_DIRECT_STAGE`` (see
vllm_ascend/distributed/lwd_data_plane/host/host_direct.py):

  * the queue skips the NPU buffer/aux allocation and hands the IO a
    None buffer (the host path's marker); the legacy path keeps the
    exact-size device contract;
  * the IO's recv callback enqueues the scatter task instead of the
    H2D + D2H bounce, with bind-before-event ordering;
  * the scatter itself lands each segment's bytes in its pinned
    destination and applies ``post_h2d`` per segment (CPU descramble).

These tests run CPU-only: destinations are plain CPU tensors, the wire
bytes are ``bytes``, and the descramble stand-in XOR matches the real
transform's semantics (position-independent 16-bit XOR).
"""

from __future__ import annotations

import queue
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.lwd_data_plane.host.lwd_host_transfer_queue import (
    LwdHostTransferQueue,
)
from vllm_ascend.distributed.lwd_data_plane.host.ucx_io import LwdNpuUcxChannelIo
from vllm_ascend.distributed.lwd_data_plane.lwd_transfer_future import (
    LwdTransferFuture,
)
from vllm_ascend.distributed.lwd_data_plane.lwd_types import (
    ConnectionId,
    LwdChannelType,
    LwdTransferRequest,
)

_XOR_K = torch.tensor(0x5A5A, dtype=torch.int16)


def _request(**overrides: object) -> LwdTransferRequest:
    values: dict[str, object] = {
        "channel": LwdChannelType.UP,
        "op": "recv",
        "dp_idx": 0,
        "num_elements": 4,
        "seqno": 0,
    }
    values.update(overrides)
    return LwdTransferRequest(**values)


def _queue() -> LwdHostTransferQueue:
    return LwdHostTransferQueue(
        connection=ConnectionId(0, 0, 0),
        channel_type=LwdChannelType.UP,
        op="recv",
    )


class _FakeIo:
    """Records submit_recv without touching a link or a device."""

    def __init__(self) -> None:
        self.calls: list[SimpleNamespace] = []

    def submit_recv(self, seqno, req, buffer, aux_buffer, future, post_h2d=None):
        self.calls.append(
            SimpleNamespace(
                seqno=seqno,
                req=req,
                buffer=buffer,
                aux_buffer=aux_buffer,
                future=future,
                post_h2d=post_h2d,
            )
        )
        return future


def _recv_io() -> LwdNpuUcxChannelIo:
    """A recv IO shaped for the host path only (no link, no device)."""
    io = object.__new__(LwdNpuUcxChannelIo)
    io.tag = "lwd_up/recv"
    io._tr_submit_recv = False
    io._tr_recv_done = False
    io._tr_host_stage = False
    io._failed: list[object] = []
    io._ch = SimpleNamespace(fail=lambda err: io._failed.append(err))
    io._scatter_q = queue.Queue()
    return io


def _wire_bytes(tensor: torch.Tensor) -> bytes:
    return bytes(tensor.contiguous().view(torch.uint8).tolist())


def _xor_stand_in(tensor: torch.Tensor, _req: object) -> None:
    """Mimics the queue's post_h2d closure (same in-place int16 XOR)."""
    tensor.view(torch.int16).bitwise_xor_(_XOR_K)


# --------------------------------------------------------------------- #
# Queue: NPU buffer / aux allocation is skipped on the host path        #
# --------------------------------------------------------------------- #


def test_execute_recv_host_direct_passes_no_device_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LWD_UCX_HOST_DIRECT_STAGE", "1")
    dst = torch.zeros(4, dtype=torch.bfloat16)
    req = _request(stage_segments=[(dst, 0, 4)])
    future = LwdTransferFuture(req, [], None)
    io = _FakeIo()

    _queue()._execute_recv(req, io, future)

    assert len(io.calls) == 1
    assert io.calls[0].buffer is None
    assert io.calls[0].aux_buffer is None
    assert io.calls[0].future is future


def test_execute_recv_legacy_keeps_device_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LWD_UCX_HOST_DIRECT_STAGE", "0")
    dst = torch.zeros(4, dtype=torch.bfloat16)
    slot = torch.zeros(4, dtype=torch.bfloat16)
    req = _request(recv_buffer=slot, stage_segments=[(dst, 0, 4)])
    future = LwdTransferFuture(req, [], None)
    io = _FakeIo()

    _queue()._execute_recv(req, io, future)

    assert len(io.calls) == 1
    assert io.calls[0].buffer is slot
    assert io.calls[0].aux_buffer is None


def test_execute_recv_host_direct_rejects_aux_off_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LWD_UCX_HOST_DIRECT_STAGE", "1")
    req = _request(
        channel=LwdChannelType.DOWN,
        stage_segments=[(torch.zeros(4, dtype=torch.bfloat16), 0, 4)],
        aux_num_elements=3,
    )

    with pytest.raises(RuntimeError, match="aux payload is only supported"):
        _queue()._execute_recv(req, _FakeIo(), None)


# --------------------------------------------------------------------- #
# IO: the recv callback enqueues the scatter instead of H2D + D2H       #
# --------------------------------------------------------------------- #


def test_recv_callback_enqueues_scatter_task(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LWD_UCX_HOST_DIRECT_STAGE", "1")
    orig = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    data = _wire_bytes(orig)
    dst = torch.zeros(4, dtype=torch.bfloat16)
    req = _request(stage_segments=[(dst, 0, 4)])
    future = LwdTransferFuture(req, [], None)
    io = _recv_io()

    cb = io._recv_cb(None, None, future, req, None)
    cb(SimpleNamespace(error=None, tag=0, data=data))

    task = io._scatter_q.get_nowait()
    scatter_data, scatter_req, post_h2d, event, scatter_future = task
    assert scatter_data is data
    assert scatter_req is req
    assert scatter_future is future
    # bind-before-event: the handle exists while the event is still pending
    assert not event.query()
    assert future.done() is False

    io._do_host_stage(scatter_data, scatter_req, post_h2d)
    event.set()
    assert torch.equal(dst, orig)
    assert future.done() is True


def test_recv_callback_scatter_applies_post_h2d_per_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LWD_UCX_HOST_DIRECT_STAGE", "1")
    orig = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    # wire carries the scrambled form; the stand-in descramble must restore it
    scrambled = orig.clone()
    scrambled.view(torch.int16).bitwise_xor_(_XOR_K)
    data = _wire_bytes(scrambled)
    dst = torch.zeros(4, dtype=torch.bfloat16)
    req = _request(stage_segments=[(dst, 0, 4)])
    future = LwdTransferFuture(req, [], None)
    io = _recv_io()

    cb = io._recv_cb(None, None, future, req, _xor_stand_in)
    cb(SimpleNamespace(error=None, tag=0, data=data))
    scatter_data, scatter_req, post_h2d, event, _ = io._scatter_q.get_nowait()

    io._do_host_stage(scatter_data, scatter_req, post_h2d)
    event.set()

    assert torch.equal(dst, orig)


def test_host_stage_size_mismatch_fails_future_and_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LWD_UCX_HOST_DIRECT_STAGE", "1")
    dst = torch.zeros(4, dtype=torch.bfloat16)
    req = _request(stage_segments=[(dst, 0, 4)])
    future = LwdTransferFuture(req, [], None)
    io = _recv_io()

    cb = io._recv_cb(None, None, future, req, None)
    cb(SimpleNamespace(error=None, tag=0, data=b"\x00" * 3))

    assert future.done() is True  # ERROR status
    with pytest.raises(RuntimeError, match="lwd-comm op failed"):
        future.result()
    assert len(io._failed) == 1
    assert io._scatter_q.empty()


def test_submit_recv_rejects_none_buffer_without_segments() -> None:
    io = _recv_io()
    req = _request()  # no stage_segments

    with pytest.raises(RuntimeError, match="stage_segments"):
        io.submit_recv(0, req, None, None, object())


def test_submit_recv_rejects_host_path_without_scatter_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LWD_UCX_HOST_DIRECT_STAGE", "1")
    io = _recv_io()
    io._scatter_q = None  # built with the switch off, flipped at runtime
    req = _request(stage_segments=[(torch.zeros(4, dtype=torch.bfloat16), 0, 4)])

    with pytest.raises(RuntimeError, match="scatter thread"):
        io.submit_recv(0, req, None, None, object())
