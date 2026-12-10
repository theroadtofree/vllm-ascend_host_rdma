# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compatibility import for the public LWD Hash table loader."""

from vllm.v1.worker.lwd_edge.lwd_hash_tables import load_tid2eid_tables

__all__ = ["load_tid2eid_tables"]
