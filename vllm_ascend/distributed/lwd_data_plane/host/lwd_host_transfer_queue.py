# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compatibility imports for the public LWD host transfer queue."""

from vllm.distributed.lwd.host.lwd_host_transfer_queue import (
    LwdHostTransferQueue,
    lwd_init_host_data_plane,
)

__all__ = ["LwdHostTransferQueue", "lwd_init_host_data_plane"]
