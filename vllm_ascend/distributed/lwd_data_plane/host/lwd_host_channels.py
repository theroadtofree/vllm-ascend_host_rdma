# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Forward the vLLM Host channel module without a parallel API list."""

from typing import Any

from vllm.distributed.lwd.host import lwd_host_channels as _host_channels

__all__ = [name for name in dir(_host_channels) if not name.startswith("_")]


def __getattr__(name: str) -> Any:
    return getattr(_host_channels, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_host_channels)))
