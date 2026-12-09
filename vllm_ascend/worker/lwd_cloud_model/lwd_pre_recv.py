# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LWD early receive hints and completion watermarks.

The engine sends one hint per announced UP chunk over a dedicated message
queue. The cloud endpoint plans per-request host staging from the hint's row
tables, posts the receive, and reports each completed chunk as its channel
watermark plus cumulative per-request arrival rows. A connection failure is
reported as ``(connection, "error", seqno, repr(exc))``; its receive state is
retired without stopping service to other connections.

Both queues bypass ``rpc_broadcast_mq``, whose single consumer can block in
model execution. The hint reader handle travels through the environment; the
engine obtains the done-writer handle through ``collective_rpc``. Handles use
JSON rather than pickle.

Non-endpoint ranks own neither a cross-node receive nor host staging, so they
do not participate in this protocol.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.lwd_logger import lwd_logger

from vllm_ascend import envs
from vllm_ascend.distributed.lwd_data_plane.lwd_types import ConnectionId, LwdChannelType

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue

_SIDEBAND_MAX_CHUNK_BYTES = 4096
_SIDEBAND_MAX_CHUNKS = 64


class LwdRecvHintFields(NamedTuple):
    connection: ConnectionId
    seqno: int
    num_tokens: int
    aux_rows: int
    req_ids: list[str]
    rows: list[int]
    prompt_offsets: list[int]
    prompt_lens: list[int]
    refills: list[bool]
    prefix_nonces: list[int]


def make_recv_hint(
    seqno: int,
    num_tokens: int,
    aux_rows: int = 0,
    *,
    connection_id: ConnectionId,
    req_ids: list[str],
    rows: list[int],
    prompt_offsets: list[int],
    prompt_lens: list[int],
    refills: list[bool] | None = None,
    prefix_nonces: list[int] | None = None,
) -> dict[str, Any]:
    """Build one UP hint with the complete per-request chunk geometry."""
    return {
        "connection_id": connection_id,
        "channel": LwdChannelType.UP,
        "seqno": int(seqno),
        "num_tokens": int(num_tokens),
        "aux_rows": int(aux_rows),
        "req_ids": list(req_ids),
        "rows": [int(value) for value in rows],
        "prompt_offsets": [int(value) for value in prompt_offsets],
        "prompt_lens": [int(value) for value in prompt_lens],
        "refills": [bool(value) for value in (refills or ())],
        "prefix_nonces": list(prefix_nonces or ()),
    }


def hint_fields(hint: dict[str, Any]) -> LwdRecvHintFields | None:
    """Return validated hint fields, or None for inconsistent geometry."""
    if not isinstance(hint, dict):
        return None
    table_names = ("req_ids", "rows", "prompt_offsets", "prompt_lens")
    if any(not isinstance(hint.get(name), list) for name in table_names):
        return None
    if any(not isinstance(hint.get(name, []), list) for name in ("refills", "prefix_nonces")):
        return None
    try:
        connection = hint.get("connection_id")
        if not isinstance(connection, ConnectionId):
            return None
        fields = LwdRecvHintFields(
            connection=connection,
            seqno=int(hint["seqno"]),
            num_tokens=int(hint["num_tokens"]),
            aux_rows=int(hint["aux_rows"]),
            req_ids=list(hint["req_ids"]),
            rows=[int(value) for value in hint["rows"]],
            prompt_offsets=[int(value) for value in hint["prompt_offsets"]],
            prompt_lens=[int(value) for value in hint["prompt_lens"]],
            refills=[bool(value) for value in hint.get("refills", [])],
            prefix_nonces=list(hint.get("prefix_nonces", [])),
        )
    except (KeyError, TypeError, ValueError):
        return None
    tables = (fields.req_ids, fields.rows, fields.prompt_offsets, fields.prompt_lens)
    if not fields.req_ids or len({len(table) for table in tables}) != 1:
        return None
    if any(not isinstance(req_id, str) or not req_id for req_id in fields.req_ids):
        return None
    if len(set(fields.req_ids)) != len(fields.req_ids):
        return None
    if fields.seqno < 0 or fields.num_tokens <= 0 or not 0 <= fields.aux_rows <= fields.num_tokens:
        return None
    if any(rows <= 0 or prompt_len <= 0 for rows, prompt_len in zip(fields.rows, fields.prompt_lens)):
        return None
    if any(offset < 0 for offset in fields.prompt_offsets) or sum(fields.rows) != fields.num_tokens:
        return None
    if any(
        offset + rows > prompt_len
        for offset, rows, prompt_len in zip(fields.prompt_offsets, fields.rows, fields.prompt_lens)
    ):
        return None
    if any(not isinstance(nonce, int) or isinstance(nonce, bool) or nonce < 0 for nonce in fields.prefix_nonces):
        return None
    if len(fields.refills) > len(fields.req_ids) or len(fields.prefix_nonces) > len(fields.req_ids):
        return None
    fields.refills.extend([False] * (len(fields.req_ids) - len(fields.refills)))
    fields.prefix_nonces.extend([0] * (len(fields.req_ids) - len(fields.prefix_nonces)))
    return fields


# ---------------------------------------------------------------------- #
# Bypass MQ lifecycle                                                    #
# ---------------------------------------------------------------------- #
def _new_sideband_mq() -> MessageQueue:
    """A 1-reader 1-writer bypass MQ (hint and report share the spec; only the endpoint rank participates)."""
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    return MessageQueue(
        1,
        1,
        max_chunk_bytes=_SIDEBAND_MAX_CHUNK_BYTES,
        max_chunks=_SIDEBAND_MAX_CHUNKS,
    )


def _encode_handle(handle: Handle) -> str:
    """Encode a MessageQueue handle into an env-safe ASCII string.

    Every Handle field is a JSON-native type, so the sideband handoff
    never needs pickle (a forbidden import in this repo).
    """
    return base64.b64encode(json.dumps(asdict(handle)).encode("ascii")).decode("ascii")


def _decode_handle(raw: str) -> Handle:
    """Rebuild a Handle from its JSON encoding.

    JSON arrays come back as lists; restore the tuple the MessageQueue
    expects in buffer_handle.
    """
    fields = json.loads(base64.b64decode(raw))
    if fields.get("buffer_handle") is not None:
        fields["buffer_handle"] = tuple(fields["buffer_handle"])
    from vllm.distributed.device_communicators.shm_broadcast import Handle

    return Handle(**fields)


def _hint_env_key(connection: ConnectionId) -> str:
    return envs.lwd_recv_hint_mq_env(connection)


def create_hint_mq(connection_id: ConnectionId) -> MessageQueue:
    """Engine side: create the hint MQ (writer) and export the handle to
    the environment.

    Must be called before workers are created (they rebuild the reader
    from the env at startup); both fork and spawn inherit via env vars.
    """
    mq = _new_sideband_mq()
    os.environ[_hint_env_key(connection_id)] = _encode_handle(mq.export_handle())
    return mq


def attach_hint_mq(connection_id: ConnectionId) -> MessageQueue | None:
    """Worker side: rebuild the hint MQ reader from the handle in the
    environment.

    Returns None when no handle exists (this role takes no hints): the
    comm thread still runs reporting, so a missing hint only delays the
    early recv, never stalls the watermark.
    """
    raw = os.environ.get(_hint_env_key(connection_id))
    if raw is None:
        return None
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    return MessageQueue.create_from_handle(_decode_handle(raw), 0)


def create_report_mq() -> MessageQueue:
    """Worker side: create the done MQ (writer); the engine fetches its
    handle over ``collective_rpc`` once the executor is up."""
    return _new_sideband_mq()


# ---------------------------------------------------------------------- #
# Scheduler process side: hint dispatch + completion watermark           #
# ---------------------------------------------------------------------- #
_hint_senders: dict[ConnectionId, Callable[[dict[str, Any]], None]] = {}
_watermarks: dict[tuple[ConnectionId, LwdChannelType], int] = {}
_lock = threading.Lock()

LwdIrecvCompletion = tuple[ConnectionId, LwdChannelType, int]


def register_hint_sender(
    sender: Callable[[dict[str, Any]], None],
    connection_id: ConnectionId,
) -> None:
    """Install the reliable hint transport for one engine connection.

    Losing a hint leaves its receive unposted and stalls the watermark.
    """
    _hint_senders[connection_id] = sender


def post_irecv_hint(hint: dict[str, Any]) -> None:
    """Send one validated recv hint to its connection's comm thread."""
    fields = hint_fields(hint)
    if fields is None:
        raise ValueError(f"[LWD] malformed early-recv hint: {hint!r}")
    sender = _hint_senders.get(fields.connection)
    if sender is None:
        # The engine registers every sender during startup, before accepting
        # edge messages. Never substitute another connection's sender: losing
        # or misrouting the hint would stall the pre-recv gate forever.
        raise RuntimeError(
            f"[LWD] early-recv hint for {fields.connection} seqno {fields.seqno} has no registered sender"
        )
    sender(hint)


def record_irecv_completions(
    items: Iterable[LwdIrecvCompletion],
) -> list[LwdIrecvCompletion]:
    """Merge completions into independent per-connection watermarks."""
    advanced: list[LwdIrecvCompletion] = []
    with _lock:
        for item in items:
            connection, channel, seqno = item
            key = (connection, channel)
            if seqno > _watermarks.get(key, -1):
                _watermarks[key] = seqno
                advanced.append(item)
    return advanced


# ---------------------------------------------------------------------- #
# EXPOSE_WIRE: serialize the cloud step behind the UP wire segment         #
# ---------------------------------------------------------------------- #

_EXPOSE_WIRE_TIMEOUT_DEFAULT_S = 10.0
_EXPOSE_WIRE_DEVICE_PLANE_WARNED = False
_MASK_RATIO_ENV = "VLLM_ASCEND_LWD_WIRE_MASK_RATIO"


def _wire_mask_ratio() -> float:
    """Masked share of in-flight receives, in [0, 1] (default 0 = expose
    every receive, the full upper bound).  0.9 leaves 9 of every 10
    receives overlapped exactly as in native operation and exposes the
    tenth.  Read on the spot; invalid values raise -- the ratio steers
    production latency, so a typo must fail as loudly as EXPOSE_WIRE's."""
    raw = os.getenv(_MASK_RATIO_ENV, "0")
    try:
        ratio = float(raw)
    except ValueError:
        raise ValueError(
            f"{_MASK_RATIO_ENV} must be a float in [0, 1], got {raw!r}"
        ) from None
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(
            f"{_MASK_RATIO_ENV} must be a float in [0, 1], got {raw!r}"
        )
    return ratio


def _wire_mask_sample(connection: ConnectionId, seqno: int | None) -> float:
    """Stable per-receive sample in [0, 1); ``sample < ratio`` = masked.

    A pure function of (connection, seqno): one receive keeps its verdict
    across every step it stays in flight (no re-rolling per step, so a
    slow receive cannot be masked now and waited later), and runs are
    reproducible -- pure arithmetic, PYTHONHASHSEED cannot touch it.
    splitmix64's finalizer rather than hash(): tuple-hashing small ints
    anti-correlates consecutive seqnos (an exposed run never exceeded
    length 1 over 20k samples) and mildly correlates some connection
    pairs, while the mixer matches independent sampling at every
    granularity."""
    h = (
        connection.edge_id * 0x9E3779B97F4A7C15
        + connection.cloud_id * 0xC2B2AE3D27D4EB4F
        + connection.dp_idx * 0x165667B19E3779F9
        + (seqno or 0) * 0x27D4EB2F165667C5
    ) & 0xFFFFFFFFFFFFFFFF
    # splitmix64 finalizer.
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 31
    return h / 0x10000000000000000


def wait_inflight_up_wire(is_host: bool, timeout_s: float | None = None) -> None:
    """Block this worker's execution until the exposed share of in-flight
    UP receives' host blocks is filled.

    Called from the endpoint worker's execute_model while EXPOSE_WIRE is
    on (default on; VLLM_ASCEND_LWD_EXPOSE_WIRE=0 opts out): receive
    posts keep their normal (early) timing, so network behaviour is
    unchanged -- only the exposed batches' execution serializes behind
    wire completion, putting the wire segment on the critical path as
    the upper-bound A/B against the wire-trace lines.
    VLLM_ASCEND_LWD_WIRE_MASK_RATIO (default 0) samples the masked
    share per receive; 1.0 degenerates to the fully native overlap.
    The wait must run in the endpoint worker's process, the sole owner
    of the comm thread, the transfer queues and the wire events: on a
    multiproc executor the EngineCore process holds none of them, and
    its request-path lwd_data_plane_comm() raises the current-config
    AssertionError -- pass ``is_host`` from the constructor-held
    topology instead, never derive the mode here.  The device plane
    (is_host=False) no-ops with a one-time notice: wire and H2D are
    fused there.  A timeout logs and releases the batch (the
    connection-failure machinery owns the rest).
    """
    global _EXPOSE_WIRE_DEVICE_PLANE_WARNED
    from vllm.v1.lwd_control.lwd_control_diag import LwdControlDiag

    if not LwdControlDiag.expose_wire_enabled():
        return
    if not is_host:
        if not _EXPOSE_WIRE_DEVICE_PLANE_WARNED:
            _EXPOSE_WIRE_DEVICE_PLANE_WARNED = True
            lwd_logger.warning(
                "[LWD][expose-wire] EXPOSE_WIRE is on (default) but the "
                "device plane fuses wire and H2D; nothing to expose"
            )
        return
    if timeout_s is None:
        try:
            timeout_s = float(
                os.getenv(
                    "VLLM_ASCEND_LWD_EXPOSE_WIRE_TIMEOUT_S",
                    _EXPOSE_WIRE_TIMEOUT_DEFAULT_S,
                )
            )
        except ValueError:
            lwd_logger.warning(
                "[LWD][expose-wire] invalid "
                "VLLM_ASCEND_LWD_EXPOSE_WIRE_TIMEOUT_S; using %.1fs",
                _EXPOSE_WIRE_TIMEOUT_DEFAULT_S,
            )
            timeout_s = _EXPOSE_WIRE_TIMEOUT_DEFAULT_S
    mask_ratio = _wire_mask_ratio()
    if mask_ratio >= 1.0:
        # Every receive sampled into the masked share: fully native
        # overlap, nothing to enumerate and nothing to wait for.
        return
    from vllm_ascend.distributed.lwd_data_plane.lwd_data_plane import (
        lwd_get_data_plane,
    )

    items = lwd_get_data_plane().inflight_wire_events(LwdChannelType.UP)
    if not items:
        return
    exposed = [
        (connection, seqno, event)
        for connection, seqno, event in items
        if _wire_mask_sample(connection, seqno) >= mask_ratio
    ]
    if not exposed:
        return
    started = time.monotonic()
    deadline = started + timeout_s
    stalled: list[tuple[ConnectionId, int | None]] = []
    for index, (_connection, _seqno, event) in enumerate(exposed):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not event.wait(remaining):
            stalled = [(connection, seqno) for connection, seqno, _ in exposed[index:]]
            break
    total_ms = (time.monotonic() - started) * 1000
    if stalled:
        lwd_logger.error(
            "[LWD][expose-wire] timeout after %.1fms: %d/%d exposed UP "
            "receive(s) still on the wire %s (mask_ratio=%.2f); the batch "
            "proceeds (the failure machinery owns the rest)",
            total_ms,
            len(stalled),
            len(exposed),
            stalled[:8],
            mask_ratio,
        )
    elif total_ms > 0.05:
        lwd_logger.info(
            "[LWD][expose-wire] waited %d/%d UP receive(s) wire %.2fms "
            "(mask_ratio=%.2f)",
            len(exposed),
            len(items),
            total_ms,
            mask_ratio,
        )
