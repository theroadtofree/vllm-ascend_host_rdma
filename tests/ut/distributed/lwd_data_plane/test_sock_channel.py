# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""sock_channel wire-level smoke tests (pure stdlib, no torch/NPU).

These run the real transport end to end over loopback: handshake (both
directions), peer-session adoption, a send/recv frame roundtrip with pool
blocks, the discard path (a byte stream must still consume the frame), and
the token-mismatch rejection. They exist because the handshake previously
failed struct.pack BEFORE any byte reached the wire -- a failure that
py_compile and every import-level check are blind to.
"""

from __future__ import annotations

import time

import pytest

from vllm_ascend.distributed.lwd_data_plane.host.sock_channel import (
    SockChannel,
    SockConfig,
    SockFrameOp,
)


def _free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _make_pair(
    token: int,
    block_mb: int = 1,
    parity: bool = False,
    parity_chunk: int | None = None,
) -> tuple[SockChannel, SockChannel, int]:
    port = _free_port()
    kwargs: dict = {"ucx_parity": parity}
    if parity_chunk is not None:
        kwargs["parity_chunk"] = parity_chunk
    cfg = SockConfig(block_mb=block_mb, token=token, **kwargs)
    server = SockChannel(cfg, name=f"srv:{port}")
    server.serve_start("127.0.0.1", port)
    client = SockChannel(cfg, name=f"cli:{port}")
    client.connect_start("127.0.0.1", port)
    return server, client, port


def _wait_ready(ch: SockChannel, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ch.ready:
            return True
        time.sleep(0.02)
    return False


class _Collector:
    """Single-shot delivery sink: remembers the first completed op."""

    def __init__(self) -> None:
        self.event = __import__("threading").Event()
        self.op: SockFrameOp | None = None

    def __call__(self, op: SockFrameOp) -> None:
        if self.op is None:
            self.op = op
            self.event.set()


def test_handshake_and_frame_roundtrip() -> None:
    server, client, _port = _make_pair(token=0xBEEF, block_mb=2)
    try:
        assert _wait_ready(server) and _wait_ready(client), "handshake never completed"

        sink = _Collector()
        server.recv(7, sink)

        blk = client.acquire_block()
        payload = bytes(range(256)) * 64  # 16 KiB
        blk.buf[: len(payload)] = payload
        sent = _Collector()
        client.send(7, blk, len(payload), sent)

        assert sent.event.wait(5.0), "send never completed"
        assert sent.op is not None and sent.op.error is None
        assert sent.op.size == len(payload)
        assert sink.event.wait(5.0), "frame never delivered"
        assert sink.op is not None and sink.op.error is None
        assert sink.op.tag == 7
        assert sink.op.size == len(payload)
        assert bytes(sink.op.frame) == payload
        server.release_block(sink.op.block)
    finally:
        client.close()
        server.close()


def test_parked_frame_delivered_on_late_recv() -> None:
    server, client, _port = _make_pair(token=0xC0FFEE, block_mb=1)
    try:
        assert _wait_ready(server) and _wait_ready(client)

        # Frame arrives BEFORE its recv is registered: parked, then paired.
        blk = client.acquire_block()
        payload = b"park-me"
        blk.buf[: len(payload)] = payload
        sent = _Collector()
        client.send(42, blk, len(payload), sent)
        assert sent.event.wait(5.0)

        deadline = time.monotonic() + 5.0
        while server._parked.get(42) is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server._parked.get(42), "frame was not parked"

        sink = _Collector()
        server.recv(42, sink)  # inline parked delivery
        assert sink.op is not None and sink.op.error is None
        assert bytes(sink.op.frame) == payload
        server.release_block(sink.op.block)
    finally:
        client.close()
        server.close()


def test_discard_consumes_frame_and_keeps_link_alive() -> None:
    server, client, _port = _make_pair(token=0xD15C, block_mb=1)
    try:
        assert _wait_ready(server) and _wait_ready(client)

        server.discard(9)  # a byte stream must still drain the frame's bytes
        blk = client.acquire_block()
        payload = b"x" * 4096
        blk.buf[: len(payload)] = payload
        sent = _Collector()
        client.send(9, blk, len(payload), sent)
        assert sent.event.wait(5.0)

        # The discarded frame must not land anywhere...
        sink = _Collector()
        server.recv(9, sink)
        assert not sink.event.is_set()
        # ...and the very next frame flows normally.
        server.recv(10, sink)
        blk2 = client.acquire_block()
        blk2.buf[:3] = b"abc"
        sent2 = _Collector()
        client.send(10, blk2, 3, sent2)
        assert sent2.event.wait(5.0)
        assert sink.event.wait(5.0)
        assert bytes(sink.op.frame) == b"abc"
        server.release_block(sink.op.block)
    finally:
        client.close()
        server.close()


def test_token_mismatch_never_becomes_ready() -> None:
    port = _free_port()
    server = SockChannel(SockConfig(block_mb=1, token=0x1111), name=f"srv:{port}")
    server.serve_start("127.0.0.1", port)
    client = SockChannel(SockConfig(block_mb=1, token=0x2222), name=f"cli:{port}")
    client.connect_start("127.0.0.1", port)
    try:
        # The listener rejects the unknown token; the supervisor keeps
        # retrying: no side may become ready.
        time.sleep(2.0)
        assert not client.ready
        assert not server.ready
    finally:
        client.close()
        server.close()


def test_extra_ports_bind_and_reject_strays() -> None:
    """MPTCP subflow landing ports: extra listeners bind, an
    application-level stray connect on them is rejected (never adopted),
    and the main link on the base port is unaffected. (Real MP_JOINs are
    kernel-consumed before accept, so a plain connect here is the stray
    path.)"""
    import socket as _socket

    port = _free_port()
    token = 0x7EC7
    server = SockChannel(SockConfig(block_mb=1, token=token), name=f"srv:{port}")
    server.serve_start("127.0.0.1", port, extra_ports=2)
    client = SockChannel(SockConfig(block_mb=1, token=token), name=f"cli:{port}")
    client.connect_start("127.0.0.1", port)
    try:
        assert _wait_ready(server) and _wait_ready(client)

        # Both extra ports accept a TCP connect and then reject the SK1
        # handshake (no token routed there): the stray must be closed by
        # the listener, not hang forever.
        for offset in (1, 2):
            stray = _socket.create_connection(("127.0.0.1", port + offset), timeout=5.0)
            stray.sendall(b"\x00" * 30)  # junk handshake
            stray.settimeout(5.0)
            try:
                data = stray.recv(1)
            except _socket.timeout:
                data = b"hang"
            assert data == b"", f"extra port {port + offset} did not reject"
            stray.close()

        # The main link still moves frames on the base port.
        sink = _Collector()
        server.recv(token, sink)
        blk = client.acquire_block()
        blk.buf[:5] = b"still"
        sent = _Collector()
        client.send(token, blk, 5, sent)
        assert sent.event.wait(5.0)
        assert sink.event.wait(5.0)
        assert bytes(sink.op.frame) == b"still"
        server.release_block(sink.op.block)
    finally:
        client.close()
        server.close()
    # After close, the registry releases the extra listeners (rebinding
    # the same ports must succeed).
    fresh = _socket.socket()
    fresh.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    fresh.bind(("127.0.0.1", port + 1))
    fresh.close()


def test_peer_restart_fires_on_new_process_session() -> None:
    """UHC1 semantics: the session fingerprint identifies the peer PROCESS,
    not the link. A link flap and reconnect keeps the session (no restart
    event); a NEW channel -- i.e. a restarted peer process -- changes it and
    must fire on_peer_restart."""
    port = _free_port()
    token = 0x55A7
    server = SockChannel(SockConfig(block_mb=1, token=token), name=f"srv:{port}")
    server.serve_start("127.0.0.1", port)
    client = SockChannel(SockConfig(block_mb=1, token=token), name=f"cli:{port}")
    client.connect_start("127.0.0.1", port)
    try:
        assert _wait_ready(server) and _wait_ready(client)
        first_session = server.peer_session

        restarted = __import__("threading").Event()
        server.on_peer_restart(restarted.set)

        # Simulate the peer process dying and coming back: a fresh channel
        # carries a fresh session fingerprint.
        client.close()
        client = SockChannel(SockConfig(block_mb=1, token=token), name=f"cli2:{port}")
        client.connect_start("127.0.0.1", port)
        assert _wait_ready(client, timeout=15.0), "restarted peer did not reconnect"

        deadline = time.monotonic() + 15.0
        while not restarted.is_set() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert restarted.is_set(), "peer-restart event never fired"
        assert server.peer_session != 0
    finally:
        client.close()
        server.close()


def test_send_pool_recycles_across_many_frames() -> None:
    """Staging-block recycle discipline the io layer must follow: the
    send-completion callback releases the block, so a 4-block pool serves
    any number of sequential frames. A lost release (the sock_io._send_done
    bug) wedges frame #5 inside acquire_block forever."""
    server, client, _port = _make_pair(token=0x4EC9, block_mb=1)
    try:
        assert _wait_ready(server) and _wait_ready(client)

        n_frames = 10  # > 4 pool blocks
        done = []
        sink = _Collector()
        server.recv(100, sink)

        def _send_all() -> None:
            for i in range(n_frames):
                blk = client.acquire_block()
                payload = bytes([i]) * 512
                blk.buf[: len(payload)] = payload
                sent = _Collector()
                client.send(
                    100,
                    blk,
                    len(payload),
                    lambda op, _b=blk: (
                        client.release_block(_b),  # the discipline under test
                        None,
                    )[1],
                )

        import threading

        worker = threading.Thread(target=_send_all, daemon=True)
        worker.start()
        worker.join(timeout=10.0)
        assert not worker.is_alive(), (
            f"sender wedged after {n_frames} frames: staging blocks are not recycled"
        )
        assert client._pool.qsize() == client._pool.blocks.__len__(), "pool drained"
    finally:
        client.close()
        server.close()




def test_parity_eager_roundtrip() -> None:
    """Below one chunk: no RTS/CTS, one plain chunk, bounce copy still runs."""
    server, client, _ = _make_pair(token=0x99A1, parity=True, parity_chunk=4096)
    try:
        assert _wait_ready(server) and _wait_ready(client)
        sink = _Collector()
        server.recv(42, sink)
        blk = client.acquire_block()
        blk.buf[:7] = b"eager!!"
        sent = _Collector()
        client.send(42, blk, 7, sent)
        assert sent.event.wait(5.0), "eager send cb never fired"
        assert sent.op.error is None
        assert sink.event.wait(5.0), "eager frame never delivered"
        assert sink.op.error is None
        assert bytes(sink.op.frame) == b"eager!!"
        server.release_block(sink.op.block)
    finally:
        client.close()
        server.close()


def test_parity_rndv_chunked_roundtrip() -> None:
    """Above one chunk: RTS/CTS exchange, chunked sends, rx bounce, and
    the payload arrives byte-identical across chunk boundaries."""
    server, client, _ = _make_pair(token=0x99A2, parity=True, parity_chunk=4096)
    payload = bytes(range(256)) * 40  # 10240 bytes = 2.5 chunks
    try:
        assert _wait_ready(server) and _wait_ready(client)
        sink = _Collector()
        server.recv(7, sink)
        blk = client.acquire_block()
        blk.buf[: len(payload)] = payload
        sent = _Collector()
        client.send(7, blk, len(payload), sent)
        assert sent.event.wait(10.0), "chunked send cb never fired"
        assert sent.op.error is None
        assert sink.event.wait(10.0), "chunked frame never delivered"
        assert sink.op.error is None
        assert bytes(sink.op.frame) == payload
        server.release_block(sink.op.block)
    finally:
        client.close()
        server.close()


def test_parity_discard_still_consumes_bytes() -> None:
    """A skipped tag's chunked frame is drained through scratch; the next
    frame lands intact."""
    server, client, _ = _make_pair(token=0x99A3, parity=True, parity_chunk=4096)
    try:
        assert _wait_ready(server) and _wait_ready(client)
        server.discard(5)
        sink = _Collector()
        server.recv(6, sink)
        # Two frames back to back: the skipped one first (chunked), then
        # a small one that must arrive after the drain.
        blk5 = client.acquire_block()
        blk5.buf[:100] = b"\x55" * 100
        sent5 = _Collector()
        client.send(5, blk5, 100, sent5)  # eager-size, drained by scratch
        blk6 = client.acquire_block()
        blk6.buf[:3] = b"ok!"
        sent6 = _Collector()
        client.send(6, blk6, 3, sent6)
        assert sent5.event.wait(5.0) and sent5.op.error is None
        assert sent6.event.wait(5.0) and sent6.op.error is None
        assert sink.event.wait(5.0), "frame after discard never delivered"
        assert sink.op.error is None
        assert bytes(sink.op.frame) == b"ok!"
        server.release_block(sink.op.block)
    finally:
        client.close()
        server.close()


def test_parity_sequential_frames_and_bidirectional() -> None:
    """Two frames queue behind the single active send (order preserved),
    and the reverse direction carries data while the loop is chunking."""
    server, client, _ = _make_pair(token=0x99A4, parity=True, parity_chunk=4096)
    up_payload = bytes(range(256)) * 24  # 6144: chunked
    try:
        assert _wait_ready(server) and _wait_ready(client)
        sink1 = _Collector()
        sink2 = _Collector()
        server.recv(1, sink1)
        server.recv(2, sink2)
        # Reverse direction concurrently: client <- server (DOWN shape).
        down_sink = _Collector()
        client.recv(9, down_sink)
        dblk = server.acquire_block()
        dblk.buf[:5] = b"down!"
        down_sent = _Collector()
        server.send(9, dblk, 5, down_sent)
        # Two queued UP sends: the second waits for the first.
        blk1 = client.acquire_block()
        blk1.buf[: len(up_payload)] = up_payload
        s1 = _Collector()
        client.send(1, blk1, len(up_payload), s1)
        blk2 = client.acquire_block()
        blk2.buf[:4] = b"tail"
        s2 = _Collector()
        client.send(2, blk2, 4, s2)
        assert s1.event.wait(10.0) and s1.op.error is None
        assert s2.event.wait(10.0) and s2.op.error is None
        assert sink1.event.wait(10.0) and sink1.op.error is None
        assert sink2.event.wait(10.0) and sink2.op.error is None
        assert bytes(sink1.op.frame) == up_payload
        assert bytes(sink2.op.frame) == b"tail"
        assert down_sent.event.wait(10.0) and down_sent.op.error is None
        assert down_sink.event.wait(10.0) and down_sink.op.error is None
        assert bytes(down_sink.op.frame) == b"down!"
        server.release_block(sink1.op.block)
        server.release_block(sink2.op.block)
        client.release_block(down_sink.op.block)
    finally:
        client.close()
        server.close()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
