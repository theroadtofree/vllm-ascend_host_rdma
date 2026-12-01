# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Host-direct staged receives: wire bytes land in the pinned request buffers.

Cloud UP prompt-embedding frames used to bounce through the NPU: wire
bytes -> H2D -> device receive slot -> segmented D2H -> per-request pinned
buffer, with the scheduler re-uploading (H2D) on dispatch.  The device slot
had no reader of its own -- ``future.result().tensor`` is discarded and the
model runner reads from the pinned buffers -- so the bounce is pure
overhead: two device copy legs, a device descramble and an NPU-event wait
on the publish path, plus a device-memory landing zone that throttles
early-recv concurrency (``LwdHostStager`` slots).

The host-direct path removes the bounce: the recv callback hands the wire
bytes to a dedicated scatter thread (one per recv IO, mirroring the send
direction's sender thread) which memcpys each ``stage_segment`` into its
pinned request buffer and descrambles it on the CPU, then completes the
future with a host event.  Only the scheduler's pinned -> NPU H2D copy
remains.  Descramble stays exact: the transform is a position-independent
16-bit XOR, so slicing the frame per segment and XOR-ing each destination
slice equals the frame-wide device descramble it replaces.

Rollout switch: ``LWD_UCX_HOST_DIRECT_STAGE`` (default on).  Set ``0`` to
restore the device bounce path (H2D + D2H + NPU receive slots); both paths
live behind the same ``stage_segments`` branch in ``ucx_io`` and the queue,
so the fallback is a runtime toggle, not a code rollback.  The value is
read per call (no caching) so deployments and tests can flip it freely.
"""

from __future__ import annotations

import os

_ENV = "LWD_UCX_HOST_DIRECT_STAGE"
_OFF_VALUES = frozenset({"0", "false", "off", "no"})


def lwd_ucx_host_direct_recv() -> bool:
    """True when staged receives go wire -> pinned without the NPU bounce."""
    return os.getenv(_ENV, "1").strip().lower() not in _OFF_VALUES
