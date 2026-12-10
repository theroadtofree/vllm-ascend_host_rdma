# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Shared bring-up for the LWD edge/cloud workers (worker layer only).

Both subclasses are selected by ``platform.py`` only for LWD deployments.
They diverge after ``init_device``: the edge hijacks ``execute_model`` for
embed/unembed direct calls (no runner forward, no KV cache), the cloud
delegates to a swapped-in ``LwdCloudModelRunner`` and owns the UP/DOWN
data plane. This base only owns what the two workers used to duplicate
verbatim: the data-plane channel handshake (after the native distributed
bring-up, which routes itself to the LWD layout when lwd_config is
present) plus the shared data-plane handle.
"""

from __future__ import annotations

from vllm.v1.lwd_observability import lwd_observability

from vllm_ascend.distributed.lwd_data_plane.lwd_data_plane import (
    lwd_get_data_plane,
)
from vllm_ascend.distributed.lwd_data_plane.lwd_payload_scrambler import (
    lwd_get_payload_scrambler,
)
from vllm_ascend.distributed.lwd_data_plane.lwd_types import (
    ConnectionId,
    LwdChannelType,
)
from vllm_ascend.worker.worker import NPUWorker


class LwdWorkerBase(NPUWorker):
    """Common bring-up shared by :class:`LwdEdgeWorker` / :class:`LwdCloudWorker`."""

    def init_device(self) -> None:
        super().init_device()
        self._init_lwd_observability()
        self._init_payload_scrambler()
        # Shared handle to the LWD data-plane singleton; both workers talk
        # to the UP/DOWN channels through it.
        self.comm_service = lwd_get_data_plane()

    def _init_lwd_observability(self) -> None:
        """Configure the worker process once; pre-configuration marks are no-ops."""

        lwd_config = getattr(self.vllm_config, "lwd_config", None)
        self._lwd_observability_owner = False
        if lwd_config is None or lwd_observability.enabled:
            return
        parallel_config = self.vllm_config.parallel_config
        dp_rank = parallel_config.data_parallel_index
        connections = tuple(
            connection for connection in lwd_config.connections if connection.connection_id.dp_idx == dp_rank
        )
        lwd_observability.configure(
            lwd_config.topology.observability,
            role=lwd_config.role,
            instance_id=lwd_config.instance_id,
            connections=connections,
            worker_rank=self.rank,
            startup_timeout_s=lwd_config.topology.control_plane.handshake_timeout_s,
            watchdog_enabled=False,
        )
        self._lwd_observability_owner = True

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            if getattr(self, "_lwd_observability_owner", False):
                lwd_observability.shutdown()

    def _init_payload_scrambler(self) -> None:
        """Bind the process-wide scrambler when feature_ctrl enables it."""
        lwd_config = getattr(self.vllm_config, "lwd_config", None)
        if lwd_config is None:
            return
        features = lwd_config.topology.feature_ctrl
        scramble = getattr(features, "scramble", None)
        if scramble is None or not scramble.enable:
            return
        if not scramble.device_id or not scramble.custom_factor:
            raise ValueError("[LWD] feature_ctrl.scramble.enable requires both device_id and custom_factor")
        lwd_get_payload_scrambler(
            device_id=scramble.device_id,
            custom_factor=scramble.custom_factor,
        )

    def lwd_model_runner_kind(self) -> str:
        return self.model_runner.runner_kind

    def _init_lwd_data_plane(self) -> None:
        # The data-plane channels MUST be built here, never in ``__init__``.
        # ``lwd_init_channels`` creates the HCCL process groups of every DP
        # connection (``dist.new_group``) and then warms them up with a
        # two-sided P2P exchange (world barrier plus the edge/cloud
        # isend/irecv pair), so it needs the distributed environment --
        # world group -- which the distributed init above only builds
        # inside ``init_device``. The executor constructs the worker first
        # and calls ``init_device`` afterwards, so running it from
        # ``__init__`` would trip the "group is not initialized"
        # assertions; the two-sided warmup additionally requires both
        # peers to reach it in the same fixed order, which only holds once
        # every rank is past its distributed init. Subclasses call this at
        # exactly the position they previously built the channels inline.
        #
        # Ascend-side MC2 groups and the vllm-side TP/EP groups need no
        # override here: native ``init_ascend_model_parallel`` routes to
        # the LWD layout itself when ``lwd_config`` is present.
        from vllm.distributed.lwd.host import (
            lwd_data_plane_is_host,
            lwd_set_peer_restart_handler,
        )

        from vllm_ascend.distributed.lwd_data_plane.lwd_channels import (
            lwd_init_channels,
        )

        if lwd_data_plane_is_host():
            lwd_set_peer_restart_handler(self._reset_lwd_peer)
        lwd_init_channels()

    def _reset_lwd_peer(
        self,
        connection: ConnectionId,
        channel: LwdChannelType,
        op: str,
        drop_early_recv: bool,
    ) -> None:
        lwd_get_data_plane().reset_channel_seqno(connection, channel, op)
        if drop_early_recv:
            from vllm_ascend.worker.lwd_cloud_model.lwd_cloud_worker import (
                drop_endpoint_early_recv,
            )

            drop_endpoint_early_recv(connection)
