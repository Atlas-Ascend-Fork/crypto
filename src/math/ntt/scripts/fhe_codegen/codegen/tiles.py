# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Inspectable staging plans; arithmetic generation is a separate consumer."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Allocation:
    name: str
    bytes: int


@dataclass(frozen=True)
class TilePlan:
    shape: tuple[int, ...]
    input_slots: int
    allocations: tuple[Allocation, ...]
    reason: str
    budget: int
    work_vectors: int
    metadata_vectors: int
    input_vectors: tuple[tuple[str, int], ...]
    buffers: tuple[Allocation, ...] = ()

    @property
    def peak_bytes(self):
        return max(item.bytes for item in self.allocations)


@dataclass(frozen=True)
class Rejection:
    allocation: str
    required_bytes: int
    budget: int
    reason: str

    @property
    def excess_bytes(self):
        return self.required_bytes - self.budget
