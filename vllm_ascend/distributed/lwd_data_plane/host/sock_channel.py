# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LWD sock wire transport (the "sock" backend of the host data plane).

Standalone sibling of the UCX UHC1 family: same link model (one TCP socket
per (connection, channel, op) direction -- the edge connects out, the cloud
serves; sockets are created MPTCP-first, falling back to plain TCP on
kernels without it), the same 4-block pool as in-flight cap / backpressure,
the same handshake identity check and the same peer-restart (session
fingerprint) / reconnect semantics. It imports nothing from libucp or from
vllm.v1.lwd_comm.data_comm; the two backends are selected per deployment
(env LWD_HOST_TRANSPORT, wired in lwd_host_channels._build_connection_ios)
and cannot interoperate (different handshake magic), so both peers must
agree.

Wire format (SK1, self-describing frames -- TCP is a pure byte stream, so
the length that UCP carried in its completion event has to travel on the
wire):

  handshake  "!4sBBIQQ"  magic "SK1\\0", version, rsvd, session, token,
                          block_bytes -- sent by BOTH sides; token and
                          block_bytes must match (startup check, the same
                          role as UHC1's max_msg check)
  frame      "!4sIQQ"     magic "SKF1", hdrlen(=24), tag(u64), length(u64),
                          then exactly `length` payload bytes

Differences vs UCX that are TCP-inherent (design, not bugs):
  * send completes when the KERNEL has accepted the bytes (sendall
    returned), not when the peer has landed them -- rndv-grade delivery
    confirmation does not exist on TCP; peer liveness rides on TCP
    keepalive (idle 5s, matching the UCX_KEEPALIVE_INTERVAL=5 deployment);
  * a discard receive must still CONSUME the frame's bytes (a byte stream
    cannot be skipped) -- one fixed scratch buffer drains them;
  * early frames are parked as whole blocks (zero-copy) and are bounded by
    the pool itself instead of a separate early_max counter;
  * a landed block is held until the consumer's H2D completes (reap hook),
    which removes UHC1's bytes() relay copy entirely.

Threading model per channel: the io layer's sender thread calls send()
synchronously (backpressure = the socket send buffer + the staging pool);
one recv thread per adopted link drives deliveries; a supervisor thread
(connect side) rebuilds broken links; the serve side relies on the shared
SockListener accept loop. The cloud's listener is shared per bound
(addr, port) with per-channel refcounting, mirroring _ensure_cloud_listener's
one-port-per-cloud-DP sharing.
"""

from __future__ import annotations

import logging
import os
import queue
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

# Standard logging only: this module stays free of torch/vllm imports and
# vllm's root logging config picks the messages up.
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------- #
# Wire constants                                                        #
# --------------------------------------------------------------------- #
_HS_MAGIC = b"SK1\0"
_HS_VERSION = 1
# session/token/block_bytes are all u64 (session is 8 random bytes -- a 32-bit
# field made struct.pack raise before the header ever reached the wire).
_HS_FMT = "!4sBBQQQ"  # magic, ver, rsvd, session, token, block_bytes
_HS_SIZE = struct.calcsize(_HS_FMT)

_FR_MAGIC = b"SKF1"
_FR_FMT = "!4sIQQ"  # magic, hdrlen, tag, length
_FR_HDR = struct.Struct(_FR_FMT)
_FR_HDR_SIZE = _FR_HDR.size  # 24

# A frame larger than the negotiated block is a protocol violation: fail
# the link instead of trying to land it (the peer's submit-side fast-fail
# should have caught it already; this is the backstop).
_DEFAULT_N_BLOCKS = 4
_HS_TIMEOUT_S = 600.0
_RECONNECT_BACKOFF_S = 0.2
_RECONNECT_BACKOFF_MAX_S = 2.0
_ACQUIRE_POLL_S = 0.05
_DRAIN_CHUNK = 1 << 20  # discard-scratch granularity (1 MiB is plenty)

_TCP_KEEPIDLE = getattr(socket, "TCP_KEEPIDLE", None)
_TCP_KEEPINTVL = getattr(socket, "TCP_KEEPINTVL", None)
_TCP_KEEPCNT = getattr(socket, "TCP_KEEPCNT", None)
_IP_TOS = getattr(socket, "IP_TOS", None)

# --- UCX-parity mode -----------------------------------------------------
# Reproduces the four structural costs of the UCX-TCP engine inside this
# backend, so a parity-mode single stream calibrates to UCX-TCP levels
# (the calibration knob is the chunk size):
#   (1) chunked sends: a frame's payload leaves in <= parity_chunk
#       separate send() calls (per-chunk syscall). The wire byte stream
#       itself is unchanged; the per-chunk on-wire header of UCT am is
#       omitted (< 0.02% of a 64KB chunk).
#   (2) receive bounce: every payload byte passes through a chunk-sized
#       scratch buffer before the landing block (one extra copy), the
#       UCT "receive copy-out buffer" + memcpy pattern.
#   (3) rendezvous: frames above one chunk exchange an SKC1 RTS/CTS
#       control frame pair before the data (one round trip plus
#       accounting) -- UCP's software RNDV shape.
#   (4) a single per-link thread drives BOTH directions in bounded
#       event-budget iterations (MAX_POLL analogue): no dedicated
#       blocking sender/recv threads, no send/receive parallelism.
# The SKC1 control frames are a wire addition: BOTH peers must set the
# mode (a parity sender to a fast-path receiver is rejected at the
# first control frame's magic, never silently cross-wired).
_PARITY_CHUNK_DEFAULT = 64 * 1024
_PARITY_MAX_POLL = 32
_PARITY_IDLE_SLEEP_S = 0.0005
_PARITY_CTL_MAGIC = b"SKC1"
_PARITY_CTS_BIT = 1 << 62


class _ParitySendState:
    """One queued parity-mode send, owned by the channel's parity loop."""

    __slots__ = ("tag", "blk", "size", "cb", "sent", "hdr_bytes", "hdr_off", "awaiting_cts")

    def __init__(self, tag: int, blk: "SockBlock", size: int, cb: Any) -> None:
        self.tag = tag
        self.blk = blk
        self.size = size
        self.cb = cb
        self.sent = 0
        # Partial-send-safe header: the non-blocking send may accept only a
        # prefix of the 24 bytes; re-sending the WHOLE header after a
        # partial accept would corrupt the peer's byte stream (the classic
        # parity-loop race -- a partially-sent header must resume, not restart).
        self.hdr_bytes = _FR_HDR.pack(_FR_MAGIC, _FR_HDR_SIZE, tag, size)
        self.hdr_off = 0
        self.awaiting_cts = False


@dataclass
class SockConfig:
    """Transport settings of one sock channel (mirrors the UCX fields the
    wire actually consumes; block capacity comes from the topology and must
    be identical on both peers)."""

    block_mb: int
    n_blocks: int = _DEFAULT_N_BLOCKS
    token: int = 0
    hs_timeout_s: float = _HS_TIMEOUT_S
    traffic_class: int | None = None
    # UCX-parity mode: chunk granularity is the calibration knob; the
    # control-frame protocol (3) makes the mode a both-peers contract.
    ucx_parity: bool = False
    parity_chunk: int = _PARITY_CHUNK_DEFAULT


def _pack_hs(session: int, token: int, block_bytes: int) -> bytes:
    return struct.pack(
        _HS_FMT, _HS_MAGIC, _HS_VERSION, 0, session, token, block_bytes
    )


def _sock_tune(fd: socket.socket, traffic_class: int | None) -> None:
    """Socket options applied to every data socket (connect and accepted).

    TCP_NODELAY mirrors the UCX tcp transport default (Nagle off: decode
    frames are small and must not ride a coalescing window); keepalive
    gives the dead-peer verdict (idle 5s) that UCP_ERR_HANDLING_MODE_PEER
    provided on the UCX path. Every option is best-effort: an MPTCP
    meta-socket may reject a subflow-level knob on some kernels, and the
    defaults are acceptable there.
    """
    try:
        fd.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        fd.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if _TCP_KEEPIDLE is not None:
            fd.setsockopt(socket.IPPROTO_TCP, _TCP_KEEPIDLE, 5)
        if _TCP_KEEPINTVL is not None:
            fd.setsockopt(socket.IPPROTO_TCP, _TCP_KEEPINTVL, 5)
        if _TCP_KEEPCNT is not None:
            fd.setsockopt(socket.IPPROTO_TCP, _TCP_KEEPCNT, 3)
    except OSError:
        pass  # non-Linux stacks / MPTCP meta-sockets: defaults are fine
    if traffic_class is not None and _IP_TOS is not None:
        try:
            # The configured traffic_class IS the final TOS byte (the
            # DSCP<<2|ECN encoding, e.g. the host-plane default 138 = AF41 +
            # ECT): pass it through as is, matching the UCX path's c_set_tos
            # ("the configured value as is"). Shifting here marked AF11 +
            # Not-ECT (0x28 from 138) and missed the switch's DSCP policy.
            fd.setsockopt(socket.IPPROTO_IP, _IP_TOS, int(traffic_class) & 0xFF)
        except OSError:
            pass


# IPPROTO_MPTCP (IANA 262; Python 3.12 has no named constant) creates the
# kernel MPTCP meta-socket. MPTCP's own semantics make preferring it safe:
#  * a peer WITHOUT MPTCP support makes the kernel fall this connection
#    back to ordinary TCP inside the handshake -- no wire change;
#  * a kernel WITHOUT MPTCP (<5.6, or net.mptcp.enabled=0) refuses the
#    creation itself (EPROTONOSUPPORT), which _wire_socket answers with a
#    plain-TCP socket and a one-time log line;
#  * MPTCP alone is NOT multi-stream: one initial subflow unless BOTH
#    peers are MPTCP AND the path manager is configured
#    ("ip mptcp endpoint add ... subflow" + "ip mptcp limits set subflows
#    N"). The coupled congestion control (LIA/OLIA) also caps same-path
#    aggregation at ~one flow: the wins are redundancy/failover and the
#    OPTION to add subflows, not automatic Nx bandwidth.
_IPPROTO_MPTCP = getattr(socket, "IPPROTO_MPTCP", 262)
_WIRE_PROTO_MODE: str | None = None


def _wire_socket(family: int = socket.AF_INET) -> socket.socket:
    """One wire socket: MPTCP first, plain TCP when the kernel refuses."""
    global _WIRE_PROTO_MODE
    try:
        fd = socket.socket(family, socket.SOCK_STREAM, _IPPROTO_MPTCP)
        mode = "mptcp"
    except OSError:
        fd = socket.socket(family, socket.SOCK_STREAM)
        mode = "tcp (mptcp unavailable)"
    if _WIRE_PROTO_MODE != mode:
        _WIRE_PROTO_MODE = mode
        logger.info("[lwd-sock] wire protocol: %s", mode)
    return fd


def _wire_connect(address: tuple[str, int], timeout: float) -> socket.socket:
    """socket.create_connection with the wire protocol: the stdlib helper
    takes no proto argument, so resolve explicitly and create every
    candidate through _wire_socket (same iterate-and-retry semantics)."""
    host, port = address
    try:
        infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    except OSError as exc:
        raise OSError(f"sock connect resolve {host}:{port} failed: {exc}") from exc
    last_exc: OSError | None = None
    for family, _type, _proto, _canon, sockaddr in infos:
        fd = None
        try:
            fd = _wire_socket(family)
            fd.settimeout(timeout)
            fd.connect(sockaddr)
            return fd
        except OSError as exc:
            last_exc = exc
            if fd is not None:
                fd.close()
    if last_exc is not None:
        raise last_exc
    raise OSError(f"sock connect {host}:{port}: no address resolved")


def _recv_exact(fd: socket.socket, n: int, *, what: str) -> bytearray:
    """Read exactly n bytes; a short return means the peer closed."""
    out = bytearray(n)
    mv = memoryview(out)
    got = 0
    while got < n:
        m = fd.recv_into(mv[got:], n - got)
        if m == 0:
            raise ConnectionError(f"peer closed during {what}")
        got += m
    return out


def _recv_into_exact(fd: socket.socket, mv: memoryview, n: int) -> None:
    got = 0
    while got < n:
        m = fd.recv_into(mv[got:], n - got)
        if m == 0:
            raise ConnectionError("peer closed mid-frame")
        got += m


# --------------------------------------------------------------------- #
# Block pool (bytearray blocks, the same allocation class as the UCX     #
# pool: D2H is a synchronous copy, so pinning buys nothing here)          #
# --------------------------------------------------------------------- #
class SockBlock:
    __slots__ = ("buf", "index")

    def __init__(self, index: int, block_bytes: int) -> None:
        self.buf = bytearray(block_bytes)
        self.index = index

    def view(self, size: int) -> memoryview:
        return memoryview(self.buf)[:size]


class SockBlockPool:
    """Single-size block pool; free turnover via a thread-safe queue.

    Blocks are handed out by the transport (staging for send, landing for
    recv) and returned either synchronously (send completion) or through
    the io layer's reap hook once the consumer's H2D event completes. Pool
    depth IS the in-flight cap: the recv thread blocks in acquire when all
    blocks are busy, which propagates back to the sender through TCP flow
    control.
    """

    def __init__(self, n_blocks: int, block_bytes: int) -> None:
        self.block_bytes = block_bytes
        self.blocks = [SockBlock(i, block_bytes) for i in range(n_blocks)]
        self._free: queue.Queue[SockBlock] = queue.Queue()
        for blk in self.blocks:
            self._free.put(blk)

    def qsize(self) -> int:
        return self._free.qsize()

    def get(self, timeout: float) -> SockBlock | None:
        try:
            return self._free.get(timeout=timeout)
        except queue.Empty:
            return None

    def release(self, blk: SockBlock) -> None:
        self._free.put(blk)


# --------------------------------------------------------------------- #
# Completion handle                                                     #
# --------------------------------------------------------------------- #
class SockFrameOp:
    """One completed wire op handed to the io callbacks.

    send: size is valid, frame is None. recv: frame is a memoryview of
    exactly the landed bytes (into the pool block -- keep the reference
    alive until the H2D has consumed it); error carries the link-class
    failure for broken links and failed in-flight ops.
    """

    __slots__ = ("tag", "size", "frame", "block", "error")

    def __init__(
        self,
        tag: int = 0,
        size: int = 0,
        frame: memoryview | None = None,
        block: SockBlock | None = None,
        error: Exception | None = None,
    ) -> None:
        self.tag = tag
        self.size = size
        self.frame = frame
        self.block = block
        self.error = error


# --------------------------------------------------------------------- #
# Shared cloud listener (one per bound (host, port), refcounted)          #
# --------------------------------------------------------------------- #
class SockListener:
    """Accept-loop listener shared by every channel serving one port.

    The first 30 handshake bytes carry the token that routes the
    connection to its channel (the same one-port-many-channels model as
    LwdUcxListener). Unregistered tokens are rejected at once: the edge
    reconnects, exactly like a stray UHC1 connect. The registry key is the
    bound (host, port) -- equivalent to the (cloud_id, dp_idx) key upstream
    because each cloud DP owns exactly one data port. The accept loop
    starts on the first attach; a connection racing ahead of its channel's
    registration just gets rejected and retried (the edge's supervisor
    loop is the retry).
    """

    _REGISTRY: dict[tuple[str, int], "SockListener"] = {}
    _REG_LOCK = threading.Lock()

    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port
        self._routes: dict[int, "SockChannel"] = {}
        self._refs = 0
        self._srv: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._stopped = False
        srv = _wire_socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(64)
        self._srv = srv

    @classmethod
    def get(cls, host: str, port: int) -> "SockListener":
        with cls._REG_LOCK:
            listener = cls._REGISTRY.get((host, port))
            if listener is None:
                listener = cls(host, port)
                cls._REGISTRY[(host, port)] = listener
            return listener

    @property
    def key(self) -> tuple[str, int]:
        return (self._host, self._port)

    def attach(self, token: int, channel: "SockChannel") -> None:
        with self._REG_LOCK:
            self._routes[token] = channel
            self._refs += 1
            if self._accept_thread is None:
                self._accept_thread = threading.Thread(
                    target=self._accept_loop,
                    name=f"lwd-sock-accept-{self._port}",
                    daemon=True,
                )
                self._accept_thread.start()

    def attach_idle(self) -> None:
        """Ref-counted attach WITHOUT routing any token.

        The listener exists only for the kernel to land MPTCP MP_JOIN
        subflows: joins are kernel-consumed during the TCP handshake and
        never queue to accept. Any application-level stray connect falls
        through _route's unregistered-token rejection, exactly like a
        stray on the main port. The peer's subflow/endpoint config (run
        in the containers) points the extra subflows at these ports.
        """
        with self._REG_LOCK:
            self._refs += 1
            if self._accept_thread is None:
                self._accept_thread = threading.Thread(
                    target=self._accept_loop,
                    name=f"lwd-sock-accept-{self._port}",
                    daemon=True,
                )
                self._accept_thread.start()

    def detach(self) -> None:
        with self._REG_LOCK:
            self._refs -= 1
            if self._refs > 0 or self._stopped:
                return
            self._stopped = True
            SockListener._REGISTRY.pop(self.key, None)
        srv, self._srv = self._srv, None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass

    def _accept_loop(self) -> None:
        while not self._stopped:
            srv = self._srv
            if srv is None:
                return
            try:
                fd, _addr = srv.accept()
            except OSError:
                if self._stopped:
                    return
                time.sleep(0.05)
                continue
            threading.Thread(
                target=self._route,
                args=(fd,),
                name=f"lwd-sock-hs-{self._port}",
                daemon=True,
            ).start()

    def _route(self, fd: socket.socket) -> None:
        """Read the edge's handshake header and hand the socket to the
        channel owning that token. The channel completes the handshake
        (reply + validation) and adopts; this thread then exits."""
        try:
            fd.settimeout(_HS_TIMEOUT_S)
            raw = _recv_exact(fd, _HS_SIZE, what="sock handshake")
            magic, ver, _rsvd, session, token, block_bytes = struct.unpack(
                _HS_FMT, bytes(raw)
            )
            if magic != _HS_MAGIC or ver != _HS_VERSION:
                # A non-SK1 first frame usually means the peer runs the UCX
                # backend: both peers must select the same LWD_HOST_TRANSPORT.
                raise ConnectionError(
                    f"bad sock handshake magic {magic!r} (peer speaks another"
                    " wire? check LWD_HOST_TRANSPORT on both peers)"
                )
            channel = self._routes.get(token)
            if channel is None:
                raise ConnectionError(
                    f"unregistered sock token {token:#x} on {self._host}:{self._port}"
                    f" ({len(self._routes)} registered): the topology's"
                    " connection list differs between the peers"
                )
            channel._serve_adopt(fd, session, block_bytes)
        except Exception as exc:
            logger.warning(
                "[sock] listener %s:%d rejected a connection: %r",
                self._host,
                self._port,
                exc,
            )
            try:
                fd.close()
            except OSError:
                pass


# --------------------------------------------------------------------- #
# Channel                                                               #
# --------------------------------------------------------------------- #
class SockChannel:
    """One directed sock link: socket + block pool + recv thread.

    Lifecycle (mirroring the UHC1 channel): connect/serve -> handshake ->
    adopt -> recv thread owns deliveries -> link death fails every
    in-flight op -> connect side rebuilds / serve side re-accepts. The
    io layer's surface: send / recv / discard / acquire_block /
    release_block / set_reap_hook / on_peer_restart / wait_ready / ready /
    fail / close.
    """

    def __init__(self, cfg: SockConfig, name: str) -> None:
        self._cfg = cfg
        self._name = name
        self._block_bytes = cfg.block_mb << 20
        self._pool = SockBlockPool(cfg.n_blocks, self._block_bytes)
        self._scratch = bytearray(_DRAIN_CHUNK)
        self._session = int.from_bytes(os.urandom(8), "little") or 1
        # link state (guarded by _lock)
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._gen = 0
        self._ready_ev = threading.Event()
        self._broken_ev = threading.Event()
        self._stopped = False
        self._fail_reason: Exception | None = None
        self._peer_session = 0
        self._last_adopted_session = 0
        # delivery state (guarded by _lock)
        self._waiters: dict[int, deque] = {}
        self._parked: dict[int, list[tuple[SockBlock, int]]] = {}
        self._skipped: set[int] = set()
        # user hooks
        self._restart_cbs: list[Callable[[], None]] = []
        self._reap_hook: Callable[[], None] | None = None
        # supervisor (connect side only)
        self._auto_reconnect = True
        self._sup_thread: threading.Thread | None = None
        self._listener: SockListener | None = None
        self._extra_listeners: list[SockListener] = []
        self._recv_threads: list[threading.Thread] = []
        # UCX-parity mode: the send surface becomes a queue; the per-link
        # parity loop chunks frames out and fires the completion callbacks
        # on its own thread. None keeps the fast path's synchronous send.
        self._parity_tx: queue.Queue | None = (
            queue.Queue() if cfg.ucx_parity else None
        )

    # -- construction / roles ----------------------------------------- #
    def connect_start(self, host: str, port: int, auto_reconnect: bool = True) -> None:
        """Connect side: a supervisor thread builds (and rebuilds) the
        link; submissions before the first adopt fail fast after the io
        layer's bounded reconnect-window wait."""
        self._auto_reconnect = auto_reconnect
        self._sup_thread = threading.Thread(
            target=self._supervise,
            args=(host, port),
            name=f"lwd-sock-sup-{self._name}",
            daemon=True,
        )
        self._sup_thread.start()

    def serve_start(self, host: str, port: int, extra_ports: int = 0) -> None:
        """Serve side: attach to the shared listener; each accepted token
        match adopts a fresh link. ``extra_ports`` binds additional
        consecutive listeners (port+1 .. port+N) for MPTCP subflows to
        land on -- kernel-consumed MP_JOINs, never application adopts;
        0 (default) keeps the historical single-port behaviour."""
        listener = SockListener.get(host, port)
        listener.attach(self._cfg.token, self)
        self._listener = listener
        self._extra_listeners: list[SockListener] = []
        for offset in range(1, extra_ports + 1):
            subflow_listener = SockListener.get(host, port + offset)
            subflow_listener.attach_idle()
            self._extra_listeners.append(subflow_listener)

    def _supervise(self, host: str, port: int) -> None:
        backoff = _RECONNECT_BACKOFF_S
        while not self._stopped:
            fd = None
            try:
                # Connect phase gets a short budget: a dropped route must
                # surface as a fast (logged) retry, not a 600s silent hang
                # inside warmup's window. The handshake read below restores
                # the full hs_timeout.
                fd = _wire_connect(
                    (host, port), timeout=min(self._cfg.hs_timeout_s, 10.0)
                )
                _sock_tune(fd, self._cfg.traffic_class)
                fd.sendall(_pack_hs(self._session, self._cfg.token, self._block_bytes))
                fd.settimeout(self._cfg.hs_timeout_s)
                raw = _recv_exact(fd, _HS_SIZE, what="sock handshake")
                magic, ver, _rsvd, session, token, block_bytes = struct.unpack(
                    _HS_FMT, bytes(raw)
                )
                if magic != _HS_MAGIC or ver != _HS_VERSION:
                    raise ConnectionError(f"bad sock handshake magic {magic!r}")
                if token != self._cfg.token:
                    raise ConnectionError(
                        f"sock token mismatch {token:#x} != {self._cfg.token:#x}"
                    )
                if block_bytes != self._block_bytes:
                    raise ConnectionError(
                        f"sock block_bytes mismatch {block_bytes} != "
                        f"{self._block_bytes}: block_mb must match on both peers"
                    )
                fd.settimeout(None)
                self._adopt(fd, session)
            except Exception as exc:
                if fd is not None:
                    try:
                        fd.close()
                    except OSError:
                        pass
                if self._stopped:
                    return
                # Diagnosability: an unreachable peer, a rejected token or a
                # backend mismatch would otherwise retry silently forever and
                # the edge would sit in warmup until its window expires.
                logger.warning(
                    "[sock] %s connect/handshake to %s:%d failed (retrying in %.2fs): %r",
                    self._name,
                    host,
                    port,
                    backoff,
                    exc,
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, _RECONNECT_BACKOFF_MAX_S)
                continue
            # link adopted: park until it dies, then rebuild
            self._broken_ev.wait()
            self._broken_ev.clear()
            backoff = _RECONNECT_BACKOFF_S
            if self._stopped or not self._auto_reconnect:
                return

    def _serve_adopt(self, fd: socket.socket, session: int, peer_block_bytes: int) -> None:
        """Listener thread entry: validate + reply + adopt (the accept-side
        half of the handshake; token routing already matched)."""
        try:
            if peer_block_bytes != self._block_bytes:
                raise ConnectionError(
                    f"sock block_bytes mismatch {peer_block_bytes} != "
                    f"{self._block_bytes}: block_mb must match on both peers"
                )
            _sock_tune(fd, self._cfg.traffic_class)
            fd.sendall(_pack_hs(self._session, self._cfg.token, self._block_bytes))
            fd.settimeout(None)
            self._adopt(fd, session)
        except Exception:
            try:
                fd.close()
            except OSError:
                pass

    def _adopt(self, fd: socket.socket, peer_session: int) -> None:
        with self._lock:
            self._gen += 1
            gen = self._gen
            # A link REPLACED while still alive fails its in-flight ops
            # (delivery state belongs to the old session). A FIRST
            # adoption keeps registered waiters -- pre-connect submissions
            # must survive to the new session, exactly like UHC1 tasks
            # queued before the first link; and after a BREAK the old
            # session's ops were already failed at death time, while
            # waiters registered inside the broken window belong to the
            # NEW session.
            if self._sock is not None:
                self._fail_inflight_locked(
                    ConnectionError("link replaced by a new adoption")
                )
            self._sock = fd
            self._peer_session = peer_session
            self._fail_reason = None
            restart = (
                self._last_adopted_session != 0
                and self._last_adopted_session != peer_session
            )
            self._last_adopted_session = peer_session
            self._broken_ev.clear()
            self._ready_ev.set()
        logger.info("[sock] %s link adopted (peer session=%#x)", self._name, peer_session)
        if restart:
            for cb in list(self._restart_cbs):
                cb()
        self._recv_threads = [t for t in self._recv_threads if t.is_alive()]
        if self._cfg.ucx_parity:
            # The parity engine owns the socket in NON-BLOCKING mode: every
            # send/recv treats EAGAIN as "yield to the other direction",
            # exactly the UCT progress model. The handshake above ran in
            # blocking mode; the switch happens here, before the loop owns fd.
            fd.setblocking(False)
            target = self._parity_loop
            name = f"lwd-sock-parity-{self._name}"
        else:
            target = self._recv_loop
            name = f"lwd-sock-recv-{self._name}"
        t = threading.Thread(
            target=target,
            args=(fd, gen),
            name=name,
            daemon=True,
        )
        self._recv_threads.append(t)
        t.start()

    # -- io surface ----------------------------------------------------- #
    @property
    def ready(self) -> bool:
        return self._ready_ev.is_set()

    @property
    def peer_session(self) -> int:
        return self._peer_session

    def wait_ready(self, timeout: float | None = None) -> bool:
        if timeout is None:
            self._ready_ev.wait()
            return True
        return self._ready_ev.wait(timeout)

    def on_peer_restart(self, cb: Callable[[], None]) -> None:
        """Fires once per ADOPTION whose session differs from the previous
        one (the UHC1 session-fingerprint semantics; the first adoption
        only baselines)."""
        self._restart_cbs.append(cb)

    def set_reap_hook(self, hook: Callable[[], None]) -> None:
        """Pool-starvation callback: the io layer queries pending H2D
        events and returns finished blocks. Called from acquire loops
        only, never with the channel lock held."""
        self._reap_hook = hook

    def hint_reap(self) -> None:
        hook = self._reap_hook
        if hook is not None:
            hook()

    def acquire_block(self) -> SockBlock:
        """Take one block (blocking; backpressure). Starvation drives the
        reap hook so H2D-completed blocks return promptly; a broken or
        closing link fails fast instead of parking the caller forever."""
        while True:
            if self._stopped:
                raise RuntimeError(f"sock channel {self._name} is closed")
            if not self._ready_ev.is_set():
                raise RuntimeError(
                    f"sock channel {self._name} is broken: "
                    f"{self._fail_reason!r}"
                )
            blk = self._pool.get(timeout=_ACQUIRE_POLL_S)
            if blk is not None:
                return blk
            self.hint_reap()

    def release_block(self, blk: SockBlock) -> None:
        self._pool.release(blk)

    def send(self, tag: int, blk: SockBlock, size: int, cb: Callable[[SockFrameOp], None]) -> None:
        """One frame from a pool block. Fast path: synchronous on the
        caller (io sender) thread, completion through cb BEFORE returning.
        UCX-parity mode: enqueue only -- the parity loop chunks the frame
        out and fires cb on its own thread (the block may be reused once
        cb has run, same contract)."""
        if size > self._block_bytes:
            cb(SockFrameOp(tag=tag, error=RuntimeError(
                f"frame {size} > block {self._block_bytes} on {self._name}"
            )))
            return
        if self._parity_tx is not None:
            with self._lock:
                fd = self._sock if self._ready_ev.is_set() else None
            if fd is None:
                cb(SockFrameOp(tag=tag, error=RuntimeError(
                    f"sock channel {self._name} not available: {self._fail_reason!r}"
                )))
                return
            # Queue (not enqueue-and-fail): link death between the check
            # above and consumption is covered by the parity queue drain
            # in _fail_inflight_locked.
            self._parity_tx.put((tag, blk, size, cb))
            return
        with self._lock:
            fd = self._sock if self._ready_ev.is_set() else None
            gen = self._gen
        if fd is None:
            cb(SockFrameOp(tag=tag, error=RuntimeError(
                f"sock channel {self._name} not available: {self._fail_reason!r}"
            )))
            return
        try:
            fd.sendall(_FR_HDR.pack(_FR_MAGIC, _FR_HDR_SIZE, tag, size))
            fd.sendall(blk.view(size))
        except Exception as exc:
            self._on_link_error(gen, exc)
            cb(SockFrameOp(tag=tag, error=RuntimeError(
                f"sock send failed on {self._name}: {exc!r}"
            )))
            return
        cb(SockFrameOp(tag=tag, size=size))

    def recv(self, tag: int, cb: Callable[[SockFrameOp], None]) -> None:
        """Register one receive for a tag (queue style: one arrival
        consumes one waiter; several posts pair up in order). A frame that
        already arrived is delivered inline -- the callback only enqueues
        async H2D work, so running it on the caller thread is safe."""
        with self._lock:
            parked = self._parked.get(tag)
            if parked:
                blk, size = parked.pop(0)
                if not parked:
                    self._parked.pop(tag, None)
            else:
                self._waiters.setdefault(tag, deque()).append(cb)
                return
        cb(SockFrameOp(tag=tag, size=size, frame=blk.view(size), block=blk))

    def discard(self, tag: int) -> None:
        """Silently drop this tag's frame: register the skip if it has not
        arrived yet, or drop it immediately if it is already parked. A
        byte stream cannot be skipped, so the recv thread still drains the
        frame's bytes into the scratch buffer."""
        with self._lock:
            parked = self._parked.get(tag)
            if parked:
                blk, _size = parked.pop(0)
                if not parked:
                    self._parked.pop(tag, None)
                self._pool.release(blk)
                return
            self._skipped.add(tag)

    def fail(self, reason: Any) -> None:
        """Tear the link down at once (control-plane verdict): in-flight
        ops end with ERROR and the connect side rebuilds."""
        with self._lock:
            self._on_link_error_locked(reason)

    def close(self, timeout: float = 2.0) -> None:
        self._stopped = True
        with self._lock:
            fd, self._sock = self._sock, None
            self._gen += 1
            self._ready_ev.clear()
            self._fail_inflight_locked(RuntimeError("sock channel closed"))
        self._broken_ev.set()  # wake the supervisor for a prompt exit
        if fd is not None:
            try:
                fd.close()
            except OSError:
                pass
        if self._listener is not None:
            self._listener.detach()
            self._listener = None
        for subflow_listener in getattr(self, "_extra_listeners", ()):
            subflow_listener.detach()
        self._extra_listeners = []
        for t in list(self._recv_threads):
            t.join(timeout=timeout)

    # -- internals ------------------------------------------------------ #
    def _recv_loop(self, fd: socket.socket, gen: int) -> None:
        """One adopted link's delivery loop: header -> (discard | land ->
        dispatch | park). Pool starvation reaps finished H2D blocks; a
        dead link (EOF/reset/keepalive) ends with every in-flight op
        failed."""
        while True:
            try:
                raw = _recv_exact(fd, _FR_HDR_SIZE, what="sock frame header")
                magic, hdrlen, tag, length = _FR_HDR.unpack(bytes(raw))
                if magic != _FR_MAGIC or hdrlen != _FR_HDR_SIZE:
                    raise ConnectionError(f"bad sock frame magic {magic!r}")
                if length > self._block_bytes:
                    raise ConnectionError(
                        f"sock frame {length} > block {self._block_bytes} "
                        f"on {self._name}"
                    )
                with self._lock:
                    stale = gen != self._gen
                    skipped = tag in self._skipped
                    if skipped:
                        self._skipped.discard(tag)
                if stale:
                    return
                if skipped:
                    self._drain(fd, length)
                    continue
                blk = self.acquire_block()
                with self._lock:
                    if gen != self._gen:
                        self._pool.release(blk)
                        return
                _recv_into_exact(fd, blk.view(length), length)
                self._dispatch(tag, blk, length)
            except Exception as exc:
                self._on_link_error(gen, exc)
                return

    def _drain(self, fd: socket.socket, length: int) -> None:
        mv = memoryview(self._scratch)
        got = 0
        while got < length:
            m = fd.recv_into(mv, min(_DRAIN_CHUNK, length - got))
            if m == 0:
                raise ConnectionError("peer closed mid-frame (discard)")
            got += m

    def _parity_loop(self, fd: socket.socket, gen: int) -> None:
        """UCX-parity engine: ONE thread per adopted link drives both
        directions in bounded event-budget iterations, non-blocking
        everywhere. Every unit below is one reproduced UCX cost:

        TX unit: pop a queued send -> frames above one chunk first
        exchange an SKC1 RTS/CTS pair (3) -> header -> payload leaves in
        <= parity_chunk send() calls (1); completion cb fires HERE.
        RX unit: header -> (discard | land): payload reads bounce
        through a chunk-sized scratch before the landing block (2);
        pool starvation reaps and retries without blocking the thread.
        """
        chunk = max(4096, int(self._cfg.parity_chunk))
        scratch = memoryview(bytearray(chunk))
        # NB: the header accumulator starts EMPTY -- bytearray(N) is N
        # zero bytes, and a "pre-filled" 24-byte buffer would skip the
        # header read on the very first unit and unpack pure zeros.
        hdr = bytearray()
        # Landing frame state (rx-unit local).
        tag = 0
        length = 0
        blk = None
        view = None
        got = 0
        skipping = False
        # Send state: at most ONE active send (single-threaded engine).
        active: _ParitySendState | None = None
        # Pending control bytes (RTS from us / CTS replies), flushed at
        # the top of every iteration before any budget work.
        out = bytearray()
        cts_deadline = 0.0

        class _Fail(Exception):
            """Unwind to the loop's error path after fail_link()."""

        def fail_link(exc: BaseException) -> None:
            nonlocal active
            a, active = active, None
            if a is not None:
                a.cb(SockFrameOp(tag=a.tag, error=RuntimeError(
                    f"sock send failed on {self._name}: {exc!r}"
                )))
            self._on_link_error(gen, exc)
            raise _Fail()

        def tx_unit() -> int:
            nonlocal active, out, cts_deadline
            if active is None:
                try:
                    item = self._parity_tx.get_nowait()
                except queue.Empty:
                    return 0
                active = _ParitySendState(*item)
                if active.size > chunk:
                    # (3) rendezvous: RTS first, data only after the peer's
                    # CTS comes back through the rx unit below.
                    out += _FR_HDR.pack(
                        _PARITY_CTL_MAGIC, _FR_HDR_SIZE, active.tag, active.size
                    )
                    active.awaiting_cts = True
                    cts_deadline = time.monotonic() + self._cfg.hs_timeout_s
            if active.awaiting_cts:
                if time.monotonic() > cts_deadline:
                    fail_link(TimeoutError(
                        f"parity CTS timeout on {self._name} tag={active.tag:#x}"
                    ))
                return 0
            if active.hdr_off < len(active.hdr_bytes):
                if out:
                    # A frame's header may START only after the pending
                    # control bytes drained: control frames interleave
                    # BETWEEN frames, never inside one.
                    return 0
                try:
                    n = fd.send(active.hdr_bytes[active.hdr_off :])
                except BlockingIOError:
                    return 0
                except OSError as exc:
                    fail_link(exc)
                # Resume, never restart: a partial accept must continue from
                # the offset, or the peer's stream gets header fragments plus
                # a duplicate header and desyncs (seen as a flaky "bad sock
                # frame magic" under bidirectional load).
                active.hdr_off += n
                return 1
            # Payload: NO out-check here -- the header is on the wire, this
            # frame must complete CONTIGUOUSLY. Flushing control bytes between
            # a frame's header and payload made the peer consume them as
            # payload (a 5-byte shift seen as "bad magic 00 00 18 40"); the
            # pending control bytes flush at the next frame boundary instead.
            mv = active.blk.view(active.size)
            want = min(chunk, active.size - active.sent)
            try:
                # (1) chunked send: one bounded send() call per unit --
                # a 36MB frame at the 64KB default = 576 of these.
                n = fd.send(mv[active.sent : active.sent + want])
            except BlockingIOError:
                return 0
            except OSError as exc:
                fail_link(exc)
            if n == 0:
                fail_link(ConnectionError("send returned 0"))
            active.sent += n
            if active.sent >= active.size:
                cb, atag, asize = active.cb, active.tag, active.size
                active = None
                cb(SockFrameOp(tag=atag, size=asize))
            return 1

        def rx_unit() -> int:
            nonlocal hdr, tag, length, blk, view, got, skipping, active, out
            if blk is None and not skipping:
                if len(hdr) < _FR_HDR_SIZE:
                    try:
                        n = fd.recv_into(scratch, _FR_HDR_SIZE - len(hdr))
                    except BlockingIOError:
                        return 0
                    if n == 0:
                        raise ConnectionError("peer closed")
                    hdr += scratch[:n]
                    if len(hdr) < _FR_HDR_SIZE:
                        return 1
                magic, hdrlen, tag, length = _FR_HDR.unpack(bytes(hdr))
                if magic == _PARITY_CTL_MAGIC and hdrlen == _FR_HDR_SIZE:
                    # (3) control frame: header-only, no payload.
                    hdr.clear()
                    if tag & _PARITY_CTS_BIT:
                        base = tag & ~_PARITY_CTS_BIT
                        if (
                            active is None
                            or not active.awaiting_cts
                            or active.tag != base
                        ):
                            raise ConnectionError(
                                f"unexpected CTS tag {tag:#x} on {self._name}"
                            )
                        active.awaiting_cts = False
                    else:
                        # Peer's RTS: reply CTS through the control channel.
                        out += _FR_HDR.pack(
                            _PARITY_CTL_MAGIC, _FR_HDR_SIZE,
                            tag | _PARITY_CTS_BIT, 0,
                        )
                    return 1
                if magic != _FR_MAGIC or hdrlen != _FR_HDR_SIZE:
                    raise ConnectionError(f"bad sock frame magic {magic!r}")
                if length > self._block_bytes:
                    raise ConnectionError(
                        f"sock frame {length} > block {self._block_bytes} "
                        f"on {self._name}"
                    )
                with self._lock:
                    stale = gen != self._gen
                    skip = tag in self._skipped
                    if skip:
                        self._skipped.discard(tag)
                if stale:
                    raise ConnectionError("stale link")
                if skip:
                    skipping = True
                    got = 0
                    return 1
                # Landing block: never block the engine -- reap and retry
                # on the next unit (pool starvation backpressure).
                nb = self._pool.get(timeout=0.0)
                if nb is None:
                    self.hint_reap()
                    return 0
                blk = nb
                view = nb.view(length)
                got = 0
                return 1
            if got >= length:
                # Zero-length frames (and pool-wait re-entry) complete here.
                nb, ntag, nlen = blk, tag, length
                blk = None
                hdr.clear()
                if not skipping:
                    self._dispatch(ntag, nb, nlen)
                else:
                    skipping = False
                return 1
            try:
                # (2) receive bounce: the payload passes through the
                # scratch buffer and is then copied into the landing
                # block -- one extra full-payload copy per frame.
                n = fd.recv_into(scratch, min(chunk, length - got))
            except BlockingIOError:
                return 0
            if n == 0:
                raise ConnectionError("peer closed mid-frame")
            if skipping:
                got += n
            else:
                view[got : got + n] = scratch[:n]
                got += n
            if got >= length:
                nb, ntag, nlen = blk, tag, length
                blk = None
                hdr.clear()
                if not skipping:
                    self._dispatch(ntag, nb, nlen)
                else:
                    skipping = False
            return 1

        try:
            while True:
                with self._lock:
                    if self._stopped or gen != self._gen:
                        return
                if out:
                    # Flush pending control bytes first (RTS/CTS): bounded
                    # by send availability, never blocking the engine. Only
                    # at a frame BOUNDARY: a frame whose header (or any
                    # payload byte) is already on the wire must complete
                    # contiguously -- flushing control bytes mid-frame made
                    # the peer consume them as payload and desync.
                    frame_started = (
                        active is not None
                        and (active.hdr_off > 0 or active.sent > 0)
                    )
                    if not frame_started:
                        try:
                            n = fd.send(out)
                        except BlockingIOError:
                            n = 0
                        except OSError as exc:
                            fail_link(exc)
                        del out[:n]
                # (4) bounded event budget: one TX unit and one RX unit
                # per slot, at most _PARITY_MAX_POLL units per iteration.
                events = 0
                while events < _PARITY_MAX_POLL:
                    t = tx_unit()
                    r = rx_unit()
                    events += t + r
                    if t == 0 and r == 0:
                        break
                if events == 0 and not out:
                    time.sleep(_PARITY_IDLE_SLEEP_S)
        except _Fail:
            pass
        except Exception as exc:
            if active is not None:
                active.cb(SockFrameOp(tag=active.tag, error=RuntimeError(
                    f"sock send failed on {self._name}: {exc!r}"
                )))
                active = None
            self._on_link_error(gen, exc)
        finally:
            if active is not None:
                active.cb(SockFrameOp(tag=active.tag, error=RuntimeError(
                    "sock parity loop exited"
                )))

    def _dispatch(self, tag: int, blk: SockBlock, size: int) -> None:
        with self._lock:
            waiters = self._waiters.get(tag)
            cb = waiters.popleft() if waiters else None
            if cb is None:
                self._parked.setdefault(tag, []).append((blk, size))
                return
            if not waiters:
                self._waiters.pop(tag, None)
        cb(SockFrameOp(tag=tag, size=size, frame=blk.view(size), block=blk))

    def _on_link_error(self, gen: int, exc: Exception) -> None:
        with self._lock:
            if gen != self._gen:
                return  # a stale thread reporting an already-replaced link
            self._on_link_error_locked(exc)

    def _on_link_error_locked(self, exc: Any) -> None:
        """Caller holds _lock. Marks the link dead, fails every in-flight
        op and parked frame, and lets the supervisor / accept loop bring
        the link back."""
        fd, self._sock = self._sock, None
        self._fail_reason = exc
        self._ready_ev.clear()
        self._fail_inflight_locked(exc)
        self._broken_ev.set()
        if fd is not None:
            try:
                fd.close()
            except OSError:
                pass

    def _fail_inflight_locked(self, exc: Exception | None) -> None:
        """Caller holds _lock: every registered waiter ends with ERROR
        (delivery state is unknown, never replayed -- the UHC1 rule) and
        every parked block returns to the pool."""
        for tag in list(self._waiters):
            for cb in list(self._waiters.pop(tag)):
                cb(SockFrameOp(tag=tag, error=RuntimeError(f"sock link broken: {exc!r}")))
        for tag in list(self._parked):
            for blk, _size in self._parked.pop(tag):
                self._pool.release(blk)
        self._skipped.clear()
        if self._parity_tx is not None:
            # Parity-mode sends not yet claimed by the loop: their
            # completions are owed here (the callbacks release their own
            # blocks, so nothing extra is queued back to the pool).
            while True:
                try:
                    atag, _ablk, _asize, acb = self._parity_tx.get_nowait()
                except queue.Empty:
                    break
                acb(SockFrameOp(tag=atag, error=RuntimeError(
                    f"sock link broken: {exc!r}"
                )))


def open_sock_channel(
    cfg: SockConfig,
    *,
    serve: bool,
    host: str,
    port: int,
    extra_ports: int = 0,
) -> SockChannel:
    """Factory mirroring open_transport's embedded mode: connect or serve,
    background link building, non-blocking return. ``extra_ports`` (serve
    side only) binds port+1..port+N as MPTCP subflow landing listeners."""
    name = f"{port}" if serve else f"cli:{host}:{port}"
    ch = SockChannel(cfg, name=name)
    if serve:
        ch.serve_start(host, port, extra_ports=extra_ports)
    else:
        ch.connect_start(host, port)
    return ch
