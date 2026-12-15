# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LWD sock data-plane NPU assembly layer.

The "sock" backend counterpart of ucx_io.py: same class surface
(submit_send / submit_recv / add_skipped / wait_ready / force_teardown /
on_peer_restart / shutdown), same D2H/H2D orchestration contract, backed
by sock_channel's plain-TCP wire instead of UCX. Selected by env
LWD_HOST_TRANSPORT=sock on BOTH peers (the fork lives in
lwd_host_channels._build_connection_ios); the queue, registry, watermark
and restart wiring above this class are backend-agnostic.

D2H/H2D contract, identical to the UCX backend:
  * send: the sender thread D2H-copies the snapshot tensors (synchronous
    copy, host-readable on return) into a pool staging block, binds the
    future to a host completion event, then hands the block to the wire;
    the block is reusable as soon as the wire's synchronous send returns
    (the kernel copied the bytes out -- no delivery confirmation exists on
    TCP; peer liveness rides on keepalive);
  * recv: the wire lands the frame in a pool block (recv_into, no relay
    copy -- the block is held until the H2D event completes, which is what
    the reap hook returns), the callback submits async H2D + descramble on
    the channel stream, records the NPU event and binds the future, so
    done()/wait() semantics match the UCX backend exactly.

Behavioural deltas vs the UCX backend (documented, both are TCP-inherent):
  * add_skipped still consumes the frame's bytes (byte stream -- the wire
    drains it into a scratch buffer instead of parking a discard recv);
  * a send future completes when the kernel accepted the bytes, not when
    the peer landed them;
  * peer-restart also clears the wire-level skip/park state (owned by
    sock_channel; the io layer only forwards the seqno-reset callback).
"""

from __future__ import annotations

import contextlib
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from vllm.lwd_logger import lwd_logger

from vllm_ascend.distributed.lwd_data_plane.host.sock_channel import (
    _PARITY_CHUNK_DEFAULT,
    SockConfig,
    SockFrameOp,
    open_sock_channel,
)
from vllm_ascend.distributed.lwd_data_plane.lwd_types import (
    LwdChannelType,
    LwdLinkError,
)

# Blocks per channel -- mirrors ucx_io.BLOCKS_PER_CHANNEL (pool depth =
# in-flight cap = backpressure). Defined here so this backend imports
# nothing from the UCX family.
SOCK_BLOCKS_PER_CHANNEL = 4

_HS_TIMEOUT_S = 600.0
# Poll tick of the submit-time reconnect wait (hot path cost when healthy:
# one attribute read; only a broken link ever enters the loop).
_RECONNECT_POLL_S = 0.05

# Reserved tag for frames without a seqno (same role as ucx_io's).
_NO_SEQNO_TAG = 1 << 60


def _ucx_parity_envs() -> tuple[bool, int]:
    """LWD_SOCK_UCX_PARITY (both peers, strictly '0'/'1') and the
    calibration knob LWD_SOCK_UCX_PARITY_CHUNK (bytes, default 64KB) --
    the chunk granularity of the parity engine's sends/receives. A
    mismatch between peers fails at the first control frame's magic,
    never silently cross-wires."""
    raw = os.getenv("LWD_SOCK_UCX_PARITY", "0")
    if raw not in ("0", "1"):
        raise ValueError(f"LWD_SOCK_UCX_PARITY must be '0' or '1', got {raw!r}")
    chunk_raw = os.getenv("LWD_SOCK_UCX_PARITY_CHUNK", "")
    if not chunk_raw:
        chunk = _PARITY_CHUNK_DEFAULT
    else:
        try:
            chunk = int(chunk_raw)
        except ValueError:
            raise ValueError(
                f"LWD_SOCK_UCX_PARITY_CHUNK must be an integer byte count, "
                f"got {chunk_raw!r}"
            ) from None
    if chunk < 4096:
        raise ValueError(
            f"LWD_SOCK_UCX_PARITY_CHUNK must be >= 4096, got {chunk}"
        )
    return raw == "1", chunk


def _wire_trace(
    phase: str, tag_str: str, seqno: int | None, size: int | None, err: Any = None
) -> None:
    """One wire-segment sample, format-identical to the UCX backend's so
    log tooling parses both uniformly (always emitted; visibility follows
    VLLM_LWD_LOG_LEVEL).  ``mono`` pairs same-host endpoints, ``wall`` pairs
    cross-host endpoints (needs NTP-synced clocks)."""
    lwd_logger.info(
        "[LWD][wire-trace] %s ch=%s tag=%s bytes=%s err=%r mono=%.6f wall=%.6f",
        phase,
        tag_str,
        seqno,
        size,
        err,
        time.monotonic(),
        time.time(),
    )


class SockDoneEvent:
    """Host completion event for a sock send future.

    The wire completes sends synchronously on the sender thread, so the
    event is already set when wait()/query() is reached; is_host_event
    marks it for LwdTransferFuture.wait_on_current_stream exactly like
    LwdHostDoneEvent on the UCX path.
    """

    is_host_event = True

    def __init__(self) -> None:
        self._flag = threading.Event()

    def set(self) -> None:
        self._flag.set()

    def query(self) -> bool:
        return self._flag.is_set()

    def wait_event(self, _event_or_stream: Any) -> None:  # no-op
        pass

    def wait(self, _stream: Any = None) -> None:  # no-op
        pass


@dataclass(frozen=True)
class LwdNpuSockChannelIoConfig:
    """Static settings of one (channel, op) sock IO object.

    Field-compatible with LwdNpuUcxChannelIoConfig minus the UCX-only
    entries (listener sharing and daemon-mode transport are owned by
    sock_channel / unsupported; sl has no userspace Ethernet PCP knob and
    is accepted for topology symmetry only).
    """

    op: Literal["send", "recv"]
    up_block_mb: int
    down_block_mb: int
    host: str = ""
    port: int = 0
    serve: bool = False
    token: int = 0
    traffic_class: int | None = None
    sl: int | None = None
    submit_wait_ready_s: float = 5.0
    extra_ports: int = 0
    """Serve side only: count of extra consecutive listening ports
    (port+1 .. port+N) bound as MPTCP subflow landing listeners
    (topology: deployment.data_plane_host.mptcp_extra_ports). 0 (default)
    keeps the historical single-port behaviour."""


class LwdNpuSockChannelIo:
    """One (channel, op) LWD IO: SockChannel + sender thread + recv H2D.

    Roles mirror the UCX backend: the edge connects (host, port); the
    cloud serves (serve=True) on the shared per-port listener.
    """

    def __init__(
        self,
        channel: LwdChannelType,
        stream: torch.npu.Stream,
        config: LwdNpuSockChannelIoConfig,
    ) -> None:
        self._channel = channel
        self._op = config.op
        self._stream = stream
        self.tag = f"{channel.value}/{config.op}"
        self._stopped = False
        if not config.token:
            raise RuntimeError(
                f"{self.tag}: sock handshake token is 0; the channel wiring "
                "must pass a non-zero token derived from (dp_idx, channel, op)"
            )
        _is_up = channel is LwdChannelType.UP
        _block_mb = int(config.up_block_mb if _is_up else config.down_block_mb)
        _block_env = "data_plane_host.up_buffer_size" if _is_up else "data_plane_host.down_buffer_size"
        if _block_mb <= 0:
            raise RuntimeError(f"{self.tag}: {_block_env} must be positive, got {_block_mb}MiB")
        self._block_bytes = _block_mb << 20
        self._block_env = _block_env
        parity, parity_chunk = _ucx_parity_envs()
        if parity:
            lwd_logger.info(
                "[sock-io] ucx-parity mode on: chunk=%d (single-thread "
                "engine, chunked sends, rx bounce, rndv handshake)",
                parity_chunk,
            )
        cfg = SockConfig(
            block_mb=self._block_bytes >> 20,
            n_blocks=SOCK_BLOCKS_PER_CHANNEL,
            token=config.token,
            hs_timeout_s=_HS_TIMEOUT_S,
            traffic_class=config.traffic_class,
            ucx_parity=parity,
            parity_chunk=parity_chunk,
        )
        self._ch = open_sock_channel(
            cfg,
            serve=config.serve,
            host=config.host,
            port=config.port,
            extra_ports=config.extra_ports if config.serve else 0,
        )
        self._submit_wait_ready_s = config.submit_wait_ready_s
        # Recv-block recycling: the wire hands landed blocks to the H2D
        # consumer and the pool only gets them back here, once the
        # recorded NPU event reports the copy done. Starvation (acquire
        # with an empty pool) drives this hook from the wire's acquire
        # loop, so no extra reaper thread is needed.
        self._recycles: list[tuple[Any, Any]] = []
        self._recycle_lock = threading.Lock()
        self._ch.set_reap_hook(self._reap_recycles)
        # Send direction: task queue + sender thread (staging blocks come
        # from the wire pool via ch.acquire_block; this layer never
        # allocates transport memory).
        self._sq: queue.Queue[tuple | None] = queue.Queue()
        self._send_thread: threading.Thread | None = None
        if config.op == "send":
            self._send_thread = threading.Thread(
                target=self._sender_loop,
                name=f"lwd-sock-send-{self.tag}",
                daemon=True,
            )
            self._send_thread.start()
        # Dedicated copy stream for segmented D2H staging (recv side), built
        # here rather than on a delivery thread.
        self._copy_stream: torch.npu.Stream | None = (
            torch.npu.Stream() if config.op == "recv" else None
        )
        # First-frame delimitation traces (same gates as the UCX backend).
        self._tr_submit_send = True
        self._tr_send_done = True
        self._tr_d2h = True
        self._tr_submit_recv = True
        self._tr_recv_done = True
        lwd_logger.info(
            "[sock-io] %s %s %s:%d token=%#x blocks=%dx%dMiB",
            self.tag,
            "serve" if config.serve else "connect",
            config.host or "<listener>",
            config.port,
            config.token,
            SOCK_BLOCKS_PER_CHANNEL,
            self._block_bytes >> 20,
        )

    # ------------------------------------------------------------------ #
    # Queue call surface                                                  #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _nbytes(tensor: Any) -> int:
        # symbolic-meta-ok: host-side frame size in bytes, not a meta shape
        return tensor.numel() * tensor.element_size()

    @classmethod
    def _frame_nbytes(cls, tensor: Any, aux_tensor: Any) -> int:
        aux_bytes = cls._nbytes(aux_tensor) if aux_tensor is not None else 0
        return cls._nbytes(tensor) + aux_bytes

    def _raise_if_frame_too_large(self, seqno: int | None, tensor: Any, aux_tensor: Any) -> None:
        """Fail at submit time, before queueing a frame the peer cannot hold."""
        total = self._frame_nbytes(tensor, aux_tensor)
        if total <= self._block_bytes:
            return
        raise RuntimeError(
            f"[lwd-sock] {self.tag} seqno={seqno}: frame "
            f"{total / 2**20:.1f}MiB ({total} B) > "
            f"{self._block_env}={self._block_bytes >> 20}MiB; "
            f"increase {self._block_env} on both edge and cloud "
            "(or reduce max_num_batched_tokens/chunk size)"
        )

    def _wait_reconnect_window(self) -> None:
        """Bounded submit-time wait for the link to leave a broken/reconnect
        window (the wire's live ready state drops at link death and returns
        at adoption); past the budget proceed and fail fast like any
        broken-link op."""
        waited = False
        deadline = time.monotonic() + self._submit_wait_ready_s
        while not self._ch.ready:
            waited = True
            if time.monotonic() >= deadline:
                return
            time.sleep(_RECONNECT_POLL_S)
        if waited:
            lwd_logger.info("[lwd-sock] %s submit waited out a reconnect window", self.tag)

    def submit_send(
        self,
        seqno: int | None,
        tensor: Any,
        aux_tensor: Any,
        req: Any,
        future: Any,
    ) -> None:
        # Fast fail on the edge: a frame larger than the negotiated block
        # can never reach the cloud.
        self._raise_if_frame_too_large(seqno, tensor, aux_tensor)
        # Absorb the reconnect window (peer restart / network break).
        self._wait_reconnect_window()
        # Order the D2H after the caller's producer work or it can read
        # half-written bytes under back-to-back submits (the snapshot clone
        # is enqueued asynchronously on the producer stream).
        producer = torch.npu.current_stream()
        self._stream.wait_stream(producer)
        if self._tr_submit_send:
            self._tr_submit_send = False
            lwd_logger.info(
                "[sock-trace] %s SUBMIT_SEND seqno=%s payload=%dB aux=%dB sq=%d",
                self.tag,
                seqno,
                self._nbytes(tensor),
                (self._nbytes(aux_tensor) if aux_tensor is not None else 0),
                self._sq.qsize(),
            )
        self._sq.put((seqno, tensor, aux_tensor, future))

    def submit_recv(
        self,
        seqno: int | None,
        req: Any,
        buffer: Any,
        aux_buffer: Any,
        future: Any,
        *,
        post_h2d: Any = None,
        wire_event: threading.Event | None = None,
    ) -> None:
        tag = seqno if seqno is not None else _NO_SEQNO_TAG
        if self._tr_submit_recv:
            self._tr_submit_recv = False
            lwd_logger.info(
                "[sock-trace] %s SUBMIT_RECV seqno=%s tag=%d numel=%s aux_numel=%s stage=%s",
                self.tag,
                seqno,
                tag,
                buffer.numel(),  # symbolic-meta-ok: log-only size, not a meta shape
                aux_buffer.numel() if aux_buffer is not None else 0,  # symbolic-meta-ok: log-only size
                req.stage_segments is not None,
            )
        self._ch.recv(
            tag, cb=self._recv_cb(buffer, aux_buffer, future, req, post_h2d, wire_event)
        )

    def add_skipped(self, seqno: int) -> None:
        """Silently drop this seqno's frame on the recv side. The byte
        stream must still be consumed, so the wire drains the frame into
        its scratch buffer (a late arm that finds the frame already parked
        drops it whole instead)."""
        if seqno is None or self._op != "recv":
            return
        self._ch.discard(seqno)

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ch.wait_ready(timeout=timeout)

    def force_teardown(self, reason: str) -> None:
        """Linked teardown (control-plane restart verdict): tear the link
        down at once -- in-flight ops end with ERROR and the connect side
        rebuilds."""
        self._ch.fail(reason)

    def on_peer_restart(self, cb: Callable[[], None]) -> None:
        """Register the peer-restart hook (fires on the wire's delivery of
        a changed handshake session; the wire clears its own skip/park
        state, the data plane resets seqno baselines)."""
        self._ch.on_peer_restart(cb)

    def shutdown(self, timeout: float = 2.0) -> None:
        self._stopped = True
        if self._send_thread is not None:
            self._sq.put(None)
            self._send_thread.join(timeout=timeout)
        self._ch.close(timeout=timeout)

    # ------------------------------------------------------------------ #
    # Send: pool block -> D2H -> synchronous wire send                   #
    # ------------------------------------------------------------------ #
    def _sender_loop(self) -> None:
        while True:
            task = self._sq.get()
            if task is None:
                break
            seqno, tensor, aux_tensor, future = task
            try:
                self._do_send(seqno, tensor, aux_tensor, future)
            except Exception as exc:  # noqa: BLE001
                lwd_logger.info(
                    "[sock-trace] %s SEND_FAILED seqno=%s err=%r", self.tag, seqno, exc
                )
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)

    def _do_send(self, seqno: int | None, tensor: Any, aux_tensor: Any, future: Any) -> None:
        payload_bytes = self._nbytes(tensor)
        aux_bytes = self._nbytes(aux_tensor) if aux_tensor is not None else 0
        total = payload_bytes + aux_bytes
        if total > self._block_bytes:
            # Defensive: submit_send already rejects this.
            self._raise_if_frame_too_large(seqno, tensor, aux_tensor)
            return
        # Wire-pool staging block (pool depth = in-flight cap = backpressure;
        # blocks until one frees -- the send completion releases it). A
        # broken/closing link fails fast here: link-class, so the future
        # settles as LwdLinkError like every other wire failure.
        try:
            stg = self._ch.acquire_block()
        except Exception as exc:  # noqa: BLE001
            with contextlib.suppress(Exception):
                future._finalize(
                    error=LwdLinkError(f"{self.tag} staging acquire failed: {exc!r}")
                )
            return
        tag = seqno if seqno is not None else _NO_SEQNO_TAG
        event = SockDoneEvent()
        sent = False
        try:
            t0 = time.monotonic()
            with torch.inference_mode(), torch.npu.stream(self._stream):
                mv = memoryview(stg.buf)
                dst = torch.frombuffer(mv[:payload_bytes], dtype=tensor.dtype)
                dst.copy_(tensor.reshape(dst.shape))
                if aux_bytes:
                    adst = torch.frombuffer(mv[payload_bytes:total], dtype=aux_tensor.dtype)
                    adst.copy_(aux_tensor.reshape(adst.shape))
            if self._tr_d2h:
                self._tr_d2h = False
                lwd_logger.info(
                    "[sock-trace] %s SEND_D2H seqno=%s dur=%.1fms",
                    self.tag,
                    seqno,
                    (time.monotonic() - t0) * 1000,
                )
            # bind BEFORE send: the handle must be in place before the
            # synchronous wire completion runs the callback.
            future._bind(handles=[], done_event=event)
            self._ch.send(tag, stg, total, cb=self._send_done(event, stg, future))
            sent = True
            # Wire segment start (sender view): the D2H above finished and
            # the kernel accepted the bytes (sendall returned) -- same
            # sampling point as the UCX backend's POSTED.
            _wire_trace("POSTED", self.tag, tag, total)
        finally:
            if not sent:
                # D2H/bind failed before the wire took the block: hand it
                # back the same way the completion callback would have.
                self._ch.release_block(stg)

    def _send_done(
        self,
        event: SockDoneEvent,
        stg: Any,
        future: Any,
    ) -> Callable[[SockFrameOp], None]:
        def cb(op: SockFrameOp) -> None:
            if self._tr_send_done:
                self._tr_send_done = False
                lwd_logger.info(
                    "[sock-trace] %s SEND_DONE tag=%d size=%s err=%r",
                    self.tag,
                    op.tag,
                    op.size,
                    op.error,
                )
            _wire_trace("SENT_DONE", self.tag, op.tag, op.size, op.error)
            # Completion = the kernel copied the bytes out (sendall
            # returned): the staging block MUST return to the wire pool
            # here, or the in-flight cap drains to zero and every send
            # after the 4th wedges the sender thread forever.
            self._ch.release_block(stg)
            event.set()
            if op.error is not None:
                with contextlib.suppress(Exception):
                    # Wire op errors are link-class: the consumers classify
                    # LwdLinkError as transient instead of a permanent one.
                    future._finalize(
                        error=LwdLinkError(f"{self.tag} send failed: {op.error!r}")
                    )

        return cb

    # ------------------------------------------------------------------ #
    # Recv: delivery callback -> H2D + descramble + recycle + bind         #
    # ------------------------------------------------------------------ #
    def _copy_stream_or_create(self) -> torch.npu.Stream:
        if self._copy_stream is None:
            self._copy_stream = torch.npu.Stream()
        return self._copy_stream

    def _recv_cb(
        self,
        buffer: Any,
        aux_buffer: Any,
        future: Any,
        req: Any,
        post_h2d: Any = None,
        wire_event: threading.Event | None = None,
    ) -> Callable[[SockFrameOp], None]:
        stream = self._stream
        tag_str = self.tag

        def cb(op: SockFrameOp) -> None:
            # Wire segment end: the delivery thread landed the frame in the
            # pool block (TCP recv completed), before any H2D.  Release the
            # EXPOSE_WIRE waiter first so the ordering holds even if the
            # handling below raises -- same contract as the UCX backend.
            if wire_event is not None:
                wire_event.set()
            _wire_trace("RECV_DONE", tag_str, op.tag, op.size, op.error)
            if self._tr_recv_done:
                self._tr_recv_done = False
                lwd_logger.info(
                    "[sock-trace] %s RECV_DONE tag=%d len=%s err=%r",
                    tag_str,
                    op.tag,
                    op.size,
                    op.error,
                )
            if op.error is not None:
                with contextlib.suppress(Exception):
                    future._finalize(
                        error=LwdLinkError(f"{tag_str} recv failed: {op.error!r}")
                    )
                return
            frame = op.frame  # the landed bytes, in the wire's pool block
            try:
                payload_len = self._nbytes(buffer)
                aux_len = self._nbytes(aux_buffer) if aux_buffer is not None else 0
                if payload_len + aux_len != len(frame):
                    err = ConnectionError(
                        f"payload size mismatch on {tag_str}: got {len(frame)}B "
                        f"expect {payload_len}+{aux_len}"
                    )
                    future._finalize(error=err)
                    # The H2D never started, so the landed block is safe to
                    # return right now; after this the link dies anyway.
                    self._ch.release_block(op.block)
                    self._ch.fail(err)
                    return
                with torch.inference_mode(), torch.npu.stream(stream):
                    buffer.copy_(
                        torch.frombuffer(frame[:payload_len], dtype=buffer.dtype),
                        non_blocking=True,
                    )
                    if aux_buffer is not None:
                        aux_buffer.copy_(
                            torch.frombuffer(frame[payload_len:], dtype=aux_buffer.dtype),
                            non_blocking=True,
                        )
                    # The HCCL queue descrambles after the H2D; the sock
                    # backend runs the same logic before done_event.
                    if post_h2d is not None:
                        post_h2d(buffer, req)
                    done_event = torch.npu.Event()
                    done_event.record()
                staged_event = None
                if req.stage_segments is not None:
                    staged_event = self._stage_to_buffers(buffer, req, done_event)
                future._bind(
                    handles=[],
                    done_event=done_event,
                    tensor=buffer,
                    keepalive=(),
                    aux_tensor=aux_buffer,
                    staged_event=staged_event,
                )
                # The landed block returns to the wire pool once the NPU
                # event reports the H2D complete; the recycler holds the
                # reference until then (GC safety for the frame bytes).
                with self._recycle_lock:
                    self._recycles.append((done_event, op.block))
                self._reap_recycles()
            except Exception as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)

        return cb

    def _reap_recycles(self) -> None:
        """Return H2D-completed landing blocks to the wire pool (event
        query, never a device sync). Runs on delivery threads and from the
        wire's starvation acquire; the wire never touches recycles itself
        so a device-error query simply keeps the block (fail-closed: a
        leaked block is preferable to a buffer the NPU may still read)."""
        with self._recycle_lock:
            pending = self._recycles
            if not pending:
                return
            still: list[tuple[Any, Any]] = []
            for event, blk in pending:
                try:
                    if event.query():
                        self._ch.release_block(blk)
                    else:
                        still.append((event, blk))
                except Exception:  # noqa: BLE001
                    still.append((event, blk))
            self._recycles = still

    def _stage_to_buffers(self, buffer: Any, req: Any, done_event: torch.npu.Event) -> torch.npu.Event:
        """D2H-copy the main frame per stage_segment into each request's
        pinned buffer (same semantics as the UCX backend's staging path)."""
        copy_stream = self._copy_stream_or_create()
        copy_stream.wait_event(done_event)
        with torch.npu.stream(copy_stream):
            for dst, src_off, n in req.stage_segments:
                dst.copy_(buffer[src_off : src_off + n], non_blocking=True)
            staged_event = torch.npu.Event()
            staged_event.record()
        return staged_event
