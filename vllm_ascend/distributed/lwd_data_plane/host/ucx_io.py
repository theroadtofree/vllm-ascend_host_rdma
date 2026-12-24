# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compatibility imports for the device-neutral LWD host transport."""

from vllm.distributed.lwd.host.ucx_io import (
    BLOCKS_PER_CHANNEL,
    LwdBaseUcxChannelIo,
    LwdBaseUcxChannelIoConfig,
)

LwdNpuUcxChannelIo = LwdBaseUcxChannelIo
LwdNpuUcxChannelIoConfig = LwdBaseUcxChannelIoConfig

__all__ = [
    "BLOCKS_PER_CHANNEL",
    "LwdBaseUcxChannelIo",
    "LwdBaseUcxChannelIoConfig",
    "LwdNpuUcxChannelIo",
    "LwdNpuUcxChannelIoConfig",
]
