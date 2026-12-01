# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LWD UCX data-plane NPU assembly layer.

Generic host-host transport (the vLLM repo's ``vllm.v1.lwd_comm.data_comm``
UHC1 channel family) plus NPU device orchestration (D2H/H2D) and future/callback
wiring, on top of ``LwdTransferFuture``.

Layering and responsibilities:
  * transport: LwdUcxChannel -- seqno is the tag, zero frame header, zero
    software CRC; the receive block pool is built in. Transport-layer
    supervise/reconnect is kept, but ``on_peer_restart`` is NOT wired (no seqno
    reset, no re-dispatch): a peer process restart means the whole deployment
    restarts.
  * send: sender thread + library-pool staging -- ``ch.acquire_staging()`` takes
    a pool block (pool_staging: the channel's pool blocks are not attached to
    the wildcard, they serve purely as D2H staging), one D2H copy writes
    directly into it, then ``ch.send(tag, blk.addr)``; the completion callback
    releases the staging back. Pool depth = in-flight cap = backpressure.
  * recv: ``ch.recv(tag, cb)`` callback (library IO thread) submits an async
    H2D + descramble and records an NPU event, then ``future._bind``; with
    stage_segments it further D2H-copies per segment into each request's pinned
    buffer and records staged_event.  That device bounce is the legacy path:
    with ``LWD_UCX_HOST_DIRECT_STAGE`` (default on, see host_direct.py) the
    callback instead hands the wire bytes to a scatter thread which memcpys
    each stage_segment straight into its pinned request buffer and descrambles
    on the CPU, completing the future with a host event -- no NPU slot, no
    H2D/D2H legs, only the scheduler's pinned -> NPU copy remains.
  * aux: packed contiguously (payload then aux) into ONE message; the receiver
    splits it back into two H2D copies sized by the buffers the control plane
    already knows.
  * skip: aborted seqnos get a pre-armed discard recv; peer-restart reset is
    not wired.

Deployment: both peers must use the same transport; UCX 1.22 + pinned TLS. The
RMA-put large-frame path stays off (LwdUcxConfig.put_thresh default 0). Block
capacity is per direction and comes from the topology
(``deployment.data_plane_host.up_buffer_size`` / ``down_buffer_size``):
identical on both peers and verified per link at handshake.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from vllm.logger import logger
from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_comm.data_comm.ucx_channel import (
    LwdHostDoneEvent,
    LwdUcxConfig,
    LwdUcxListener,
)
from vllm.v1.lwd_comm.data_comm.ucx_port import LwdUcxTransportPort, open_transport

from vllm_ascend.distributed.lwd_data_plane.host.host_direct import (
    lwd_ucx_host_direct_recv,
)
from vllm_ascend.distributed.lwd_data_plane.lwd_types import LwdChannelType

# Blocks per channel: absorbs the early frames and provides send backpressure.
BLOCKS_PER_CHANNEL = 4
# Early frames that arrived before their receive was pre-posted. The old
# branch allowed 4096; leaving this at LwdUcxConfig's default caps the store
# at BLOCKS_PER_CHANNEL and silently drops the oldest frame on overflow.
_EARLY_MAX = 4096
_HS_TIMEOUT_S = 600.0


# Reserved tag for frames without a seqno (production request streams all
# carry seqnos; only defends the queue's non-sequenced path — at most one
# such frame in flight at a time).
_NO_SEQNO_TAG = 1 << 60


@dataclass(frozen=True)
class LwdNpuUcxChannelIoConfig:
    """Static settings of one (channel, op) NPU IO object."""

    op: Literal["send", "recv"]
    up_block_mb: int
    down_block_mb: int
    host: str = ""
    port: int = 0
    serve: bool = False
    token: int = 0
    listener: LwdUcxListener | None = None
    transport_mode: Literal["embedded", "daemon"] = "embedded"
    traffic_class: int | None = None
    sl: int | None = None


class LwdNpuUcxChannelIo:
    """One (channel, op) LWD IO: LwdUcxChannel + sender thread + recv H2D.

    Roles: the edge connects (host, port); the cloud serves (serve=True,
    host, port) — i.e. the RECEIVER of a (channel, op) link serves.
    """

    def __init__(
        self,
        channel: LwdChannelType,
        stream: torch.npu.Stream,
        config: LwdNpuUcxChannelIoConfig,
    ) -> None:
        self._channel = channel
        self._op = config.op
        self._stream = stream
        self.tag = f"{channel.value}/{config.op}"
        self._stopped = False
        if not config.token:
            raise RuntimeError(
                f"{self.tag}: UCX handshake token is 0; ucx_channels must "
                "pass a non-zero token derived from (dp_idx, channel, op)"
            )
        # Per-direction block capacity (see the file header); identical on
        # both peers and verified per link at handshake.
        _is_up = channel is LwdChannelType.UP
        _block_mb = int(config.up_block_mb if _is_up else config.down_block_mb)
        _block_env = "data_plane_host.up_buffer_size" if _is_up else "data_plane_host.down_buffer_size"
        if _block_mb <= 0:
            raise RuntimeError(f"{self.tag}: {_block_env} must be positive, got {_block_mb}MiB")
        self._block_bytes = _block_mb << 20
        self._block_env = _block_env
        cfg = LwdUcxConfig(
            block_mb=self._block_bytes >> 20,
            n_blocks=BLOCKS_PER_CHANNEL,
            early_max=_EARLY_MAX,
            hs_timeout_s=_HS_TIMEOUT_S,
            token=config.token,
            # Send-only link: pool blocks are not attached to the
            # wildcard; they serve purely as D2H staging (cycled via
            # acquire_staging/release_staging).
            pool_staging=(config.op == "send"),
            traffic_class=config.traffic_class,
            sl=config.sl,
        )
        # Transport executor: embedded = in-process direct LwdUcxChannel
        # (default); daemon = dedicated transport daemon (ucx_daemon +
        # shm ring). The factory assembles by mode; this layer only faces
        # the LwdUcxTransportPort protocol.
        self._ch: LwdUcxTransportPort = open_transport(
            cfg,
            mode=config.transport_mode,
            serve=config.serve,
            host=config.host,
            port=config.port,
            listener=config.listener,
        )
        # No on_peer_restart registration (U1): transport-layer reconnect
        # is kept, but recovery is not promised.
        # Send direction: task queue + sender thread (staging blocks come
        # from the library pool via ch.acquire_staging; this layer never
        # allocates its own memory/MR).
        self._sq: queue.Queue[tuple | None] = queue.Queue()
        self._send_thread: threading.Thread | None = None
        if config.op == "send":
            self._send_thread = threading.Thread(target=self._sender_loop, name=f"lwd-ucx-send-{self.tag}", daemon=True)
            self._send_thread.start()
        # Host-direct staged receives: the recv callback hands the wire
        # bytes to a scatter thread (one per recv IO, mirroring the send
        # direction's sender thread) instead of bouncing them through an
        # NPU receive slot. See host_direct.py for the path and its switch.
        self._scatter_q: queue.Queue[tuple | None] | None = None
        self._scatter_thread: threading.Thread | None = None
        if config.op == "recv" and lwd_ucx_host_direct_recv():
            self._scatter_q = queue.Queue()
            self._scatter_thread = threading.Thread(
                target=self._scatter_loop,
                name=f"lwd-ucx-stage-{self.tag}",
                daemon=True,
            )
            self._scatter_thread.start()
        # skip arming (only meaningful on the recv side)
        self._skip_armed: set[int] = set()
        self._skip_lock = threading.Lock()
        # Dedicated copy stream for segmented D2H (built at recv-side
        # construction to avoid creating streams on the lib IO thread)
        self._copy_stream: torch.npu.Stream | None = torch.npu.Stream() if config.op == "recv" else None
        # First-frame delimitation traces (lwd_logger INFO, silent by default:
        # VLLM_LWD_LOG_LEVEL=info turns them on), once per IO each
        self._tr_submit_send = True
        self._tr_send_done = True
        self._tr_d2h = True
        self._tr_submit_recv = True
        self._tr_recv_done = True
        self._tr_host_stage = True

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
            f"[lwd-ucx] {self.tag} seqno={seqno}: frame "
            f"{total / 2**20:.1f}MiB ({total} B) > "
            f"{self._block_env}={self._block_bytes >> 20}MiB; "
            f"increase {self._block_env} on both edge and cloud "
            "(or reduce max_num_batched_tokens/chunk size)"
        )

    def submit_send(
        self,
        seqno: int | None,
        tensor: Any,
        aux_tensor: Any,
        req: Any,
        future: Any,
    ) -> None:
        # Fast fail on the edge: a frame larger than the negotiated block
        # can never reach the cloud. Queueing it would leave the request
        # awaiting forever because _do_send only finalizes the future.
        self._raise_if_frame_too_large(seqno, tensor, aux_tensor)
        # The caller enqueues the snapshot clone asynchronously on the
        # producer stream, while the sender thread D2Hs on this channel
        # stream. Order the D2H after that producer work or it can read
        # half-written bytes under back-to-back submits.
        producer = torch.npu.current_stream()
        self._stream.wait_stream(producer)
        if self._tr_submit_send:
            self._tr_submit_send = False
            lwd_logger.info(
                "[ucx-trace] %s SUBMIT_SEND seqno=%s payload=%dB aux=%dB sq=%d",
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
    ) -> None:
        tag = seqno if seqno is not None else _NO_SEQNO_TAG
        if buffer is None:
            # buffer=None is the host-direct staged path's marker (the queue
            # skips the NPU allocation); reject every other None-buffer call.
            if req.stage_segments is None:
                raise RuntimeError(
                    f"{self.tag} seqno={seqno}: recv without a device buffer "
                    "or stage_segments"
                )
            if self._scatter_q is None:
                raise RuntimeError(
                    f"{self.tag} seqno={seqno}: host-direct staged recv has no "
                    "scatter thread (this IO was built with "
                    "LWD_UCX_HOST_DIRECT_STAGE=0)"
                )
        if self._tr_submit_recv:
            self._tr_submit_recv = False
            lwd_logger.info(
                "[ucx-trace] %s SUBMIT_RECV seqno=%s tag=%d numel=%s aux_numel=%s stage=%s",
                self.tag,
                seqno,
                tag,
                buffer.numel() if buffer is not None else req.num_elements,  # symbolic-meta-ok: log-only size
                aux_buffer.numel() if aux_buffer is not None else req.aux_num_elements,  # symbolic-meta-ok: log-only size
                req.stage_segments is not None,
            )
        self._ch.recv(tag, cb=self._recv_cb(buffer, aux_buffer, future, req, post_h2d))

    def add_skipped(self, seqno: int) -> None:
        """Silently drop this seqno's frame on the recv side: a pre-armed
        discard recv (dedup)."""
        if seqno is None or self._op != "recv":
            return
        with self._skip_lock:
            if seqno in self._skip_armed:
                return
            self._skip_armed.add(seqno)
        # daemon mode goes through recv_discard (occupies no recv block,
        # produces no completion); embedded falls back to the generic path
        # (a cb that discards).
        discard = getattr(self._ch, "recv_discard", None)
        if discard is not None:
            discard(seqno)
        else:
            self._ch.recv(seqno, cb=lambda op: None)

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ch.wait_ready(timeout=timeout)

    def shutdown(self, timeout: float = 2.0) -> None:
        self._stopped = True
        if self._send_thread is not None:
            self._sq.put(None)
            self._send_thread.join(timeout=timeout)
        if self._scatter_thread is not None:
            self._scatter_q.put(None)
            self._scatter_thread.join(timeout=timeout)
        self._ch.close(timeout=timeout)
        with self._skip_lock:
            self._skip_armed.clear()

    # ------------------------------------------------------------------ #
    # Send: pool block (acquire_staging) -> direct D2H -> ch.send        #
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
                logger.exception("[ucx-trace] %s SEND_FAILED seqno=%s err=%r", self.tag, seqno, exc)
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)

    def _do_send(self, seqno: int | None, tensor: Any, aux_tensor: Any, future: Any) -> None:
        payload_bytes = self._nbytes(tensor)
        aux_bytes = self._nbytes(aux_tensor) if aux_tensor is not None else 0
        total = payload_bytes + aux_bytes
        if total > self._block_bytes:
            # Defensive: submit_send already rejects this; keep the sender
            # path consistent if a frame is enqueued by another caller.
            self._raise_if_frame_too_large(seqno, tensor, aux_tensor)
            return
        # Library-pool staging block (pool depth = in-flight cap, i.e.
        # backpressure; blocks until one frees — the completion callback
        # releases it back; registration/rcache handled by the library).
        stg = self._ch.acquire_staging()
        sent = False
        try:
            tag = seqno if seqno is not None else _NO_SEQNO_TAG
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
                    "[ucx-trace] %s SEND_D2H seqno=%s dur=%.1fms "
                    "(copy returned means host-readable; no such line = "
                    "stuck in D2H or staging acquire)",
                    self.tag,
                    seqno,
                    (time.monotonic() - t0) * 1000,
                )
            event = LwdHostDoneEvent()
            # bind BEFORE send: the handle must be in place before the
            # completion callback (IO thread) sets the event.
            future._bind(handles=[], done_event=event)
            self._ch.send(tag, stg.addr, total, ref=stg, cb=self._send_done(event, stg, future))
            sent = True
        finally:
            if not sent:
                self._ch.release_staging(stg)

    def _send_done(self, event: LwdHostDoneEvent, stg: Any, future: Any) -> Callable[[Any], None]:
        def cb(op) -> None:  # noqa: ANN001 - LwdUcxOp (lib IO thread)
            if self._tr_send_done:
                self._tr_send_done = False
                lwd_logger.info("[ucx-trace] %s SEND_DONE tag=%d size=%s err=%r", self.tag, op.tag, op.size, op.error)
            # op completion = data handed over: return the staging block
            # to the library pool.
            self._ch.release_staging(stg)
            event.set()
            if op.error is not None:
                with contextlib.suppress(Exception):
                    future._finalize(error=op.error)

        return cb

    # ------------------------------------------------------------------ #
    # Recv: lib IO thread callback -> H2D + descramble + staging -> bind  #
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
    ) -> Callable[[Any], None]:
        stream = self._stream
        tag_str = self.tag

        def cb(op) -> None:  # noqa: ANN001 - LwdUcxOp (lib IO thread)
            if self._tr_recv_done:
                self._tr_recv_done = False
                lwd_logger.info(
                    "[ucx-trace] %s RECV_DONE tag=%d len=%s err=%r",
                    tag_str,
                    op.tag,
                    len(op.data) if op.data is not None else None,
                    op.error,
                )
            if op.error is not None:
                with contextlib.suppress(Exception):
                    future._finalize(error=op.error)
                return
            data = op.data
            try:
                if buffer is None:
                    # Host-direct staged receive (LWD_UCX_HOST_DIRECT_STAGE):
                    # no NPU landing slot -- validate, bind the pending host
                    # event and enqueue for the scatter thread, which does
                    # the memcpys and the CPU descramble off this IO thread.
                    self._host_stage(op, data, req, post_h2d, future)
                    return
                payload_len = self._nbytes(buffer)
                aux_len = self._nbytes(aux_buffer) if aux_buffer is not None else 0
                if payload_len + aux_len != len(data):
                    err = ConnectionError(
                        f"payload size mismatch on {tag_str}: got {len(data)}B expect {payload_len}+{aux_len}"
                    )
                    future._finalize(error=err)
                    self._ch.fail(err)
                    return
                with torch.inference_mode(), torch.npu.stream(stream):
                    mv = memoryview(data)
                    buffer.copy_(torch.frombuffer(mv[:payload_len], dtype=buffer.dtype), non_blocking=True)
                    if aux_buffer is not None:
                        aux_buffer.copy_(torch.frombuffer(mv[payload_len:], dtype=aux_buffer.dtype), non_blocking=True)
                    # The HCCL queue descrambles after _bridge_and_record;
                    # UCX must run the same logic after H2D and before
                    # recording done_event.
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
                    keepalive=(data,),
                    aux_tensor=aux_buffer,
                    staged_event=staged_event,
                )
                # daemon mode: data is a shm-block view — register the H2D
                # completion event so the port reaper can return the recv
                # block (embedded's LwdUcxOp has no such method; skip).
                recycle = getattr(op, "mark_recycle", None)
                if recycle is not None:
                    recycle(done_event)
            except Exception as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)

        return cb

    def _stage_to_buffers(self, buffer: Any, req: Any, done_event: torch.npu.Event) -> torch.npu.Event:
        """D2H-copy the main frame per stage_segment into each request's
        pinned buffer.

        Same semantics as the HCCL queue's staging path: the copy stream
        first waits done_event (descramble included), segments stay FIFO
        on one stream, staged_event is recorded after the last segment.
        """
        copy_stream = self._copy_stream_or_create()
        copy_stream.wait_event(done_event)
        with torch.npu.stream(copy_stream):
            for dst, src_off, n in req.stage_segments:
                dst.copy_(buffer[src_off : src_off + n], non_blocking=True)
            staged_event = torch.npu.Event()
            staged_event.record()
        return staged_event

    # ------------------------------------------------------------------ #
    # Host-direct staged recv: wire bytes -> pinned request buffers      #
    # ------------------------------------------------------------------ #
    def _host_stage(
        self,
        op: Any,
        data: Any,
        req: Any,
        post_h2d: Any,
        future: Any,
    ) -> None:
        """Hand one host-direct staged receive to the scatter thread.

        Runs on the library IO thread, so it only validates, binds the
        (still pending) host event and enqueues -- the memcpys and the CPU
        descramble belong to the scatter thread.  Bind before the scatter
        runs: the handle must be in place before the event is set (same
        ordering rule as the send path's bind-before-send).  The aux frame
        has no cloud consumer on this path (the model runner reads the
        tails from the pinned buffers), so it is validated but not copied.
        """
        payload_len = req.num_elements * 2  # staged UP frames are bf16
        if req.aux_num_elements:
            aux_dtype = req.aux_dtype or torch.int64
            aux_len = req.aux_num_elements * aux_dtype.element_size()
        else:
            aux_len = 0
        if payload_len + aux_len != len(data):
            err = ConnectionError(
                f"payload size mismatch on {self.tag}: got {len(data)}B expect {payload_len}+{aux_len}"
            )
            future._finalize(error=err)
            self._ch.fail(err)
            return
        if req.stage_segments is None:  # defensive: submit_recv gates this
            future._finalize(
                error=RuntimeError(f"{self.tag}: host-direct recv without stage_segments")
            )
            return
        event = LwdHostDoneEvent()
        future._bind(
            handles=[],
            done_event=event,
            tensor=None,
            keepalive=(data,),
        )
        # daemon mode: the shm recv block may only return to the daemon
        # after the scatter has read it -- register the still-pending host
        # event so the port reaper polls it instead of the 1s fallback.
        recycle = getattr(op, "mark_recycle", None)
        if recycle is not None:
            recycle(event)
        if self._tr_host_stage:
            self._tr_host_stage = False
            lwd_logger.info(
                "[ucx-trace] %s HOST_STAGE seqno=%s bytes=%dB segs=%d (wire->pinned direct)",
                self.tag,
                req.seqno,
                len(data),
                len(req.stage_segments),
            )
        self._scatter_q.put((data, req, post_h2d, event, future))

    def _scatter_loop(self) -> None:
        while True:
            task = self._scatter_q.get()
            if task is None:
                break
            data, req, post_h2d, event, future = task
            try:
                self._do_host_stage(data, req, post_h2d)
                event.set()
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "[ucx-trace] %s HOST_STAGE_FAILED seqno=%s err=%r",
                    self.tag,
                    req.seqno,
                    exc,
                )
                with contextlib.suppress(Exception):
                    future._finalize(error=exc)

    def _do_host_stage(self, data: Any, req: Any, post_h2d: Any) -> None:
        """Scatter the wire bytes into the pinned request buffers (CPU).

        Segment order is FIFO on this one thread, matching the legacy
        path's single copy stream; ``post_h2d`` descrambles each landed
        slice on the CPU -- the transform is a position-independent 16-bit
        XOR, so applying it per slice equals the frame-wide device
        descramble it replaces.  Frame elements are bf16 and the pinned
        destinations are bf16 by construction (LwdHostStager's
        _make_host_buffer).
        """
        mv = memoryview(data)
        for dst, src_off, n in req.stage_segments:
            src = torch.frombuffer(mv[src_off * 2 : (src_off + n) * 2], dtype=dst.dtype)
            dst.copy_(src, non_blocking=False)
            if post_h2d is not None:
                post_h2d(dst, req)
