# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Pure UB allocation planning; no CANN, code emission, or device access."""
from dataclasses import dataclass

from .platform import DEFAULT_UB_BYTES, budget_bytes
from .tiles import Allocation, Rejection, TilePlan


@dataclass(frozen=True)
class Schedule:
    work_vectors: int
    middle_work_vectors: int
    persistent_vectors: int = 0
    rows: int = 8
    compact: bool = False
    prefetch: bool = False


def _is_strict_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_schedule(schedule):
    if (
        not isinstance(schedule, Schedule)
        or not isinstance(schedule.compact, bool)
        or not isinstance(schedule.prefetch, bool)
    ):
        raise ValueError('NTT planner requires a Schedule with boolean layout/queue flags')
    if not _is_strict_int(schedule.rows) or schedule.rows not in (4, 8):
        raise ValueError('NTT tile rows must be 4 or 8')
    for name in ('work_vectors', 'middle_work_vectors', 'persistent_vectors'):
        val = getattr(schedule, name)
        if not _is_strict_int(val) or val < 0:
            raise ValueError('schedule vector counts must be nonnegative integers')


def _compute_allocations(schedule, work, metadata, slots, inputs):
    tile_bytes = schedule.rows * 256 * 4
    allocations = {
        kind: (work + metadata + slots * count + 1) * tile_bytes
        for kind, count in inputs.items()
    }
    col_partial = 0 if schedule.compact else (schedule.rows // 4) * 256 * 4
    allocations['middle_pack'] = (
        (work + metadata + 1 + slots * inputs.get('middle', 0) + 1) * tile_bytes + col_partial
    )
    return tile_bytes, col_partial, allocations


def _build_buffers(allocations, work, metadata, slots, inputs, tile_bytes, col_partial):
    buffers = []
    for kind, expected_total in allocations.items():
        inputs_kind = 'middle' if kind == 'middle_pack' else kind
        parts = {
            'work': work * tile_bytes,
            'metadata': metadata * tile_bytes,
            'input_queue': slots * inputs.get(inputs_kind, 0) * tile_bytes,
            'output': tile_bytes,
        }
        if kind == 'middle_pack':
            parts['pack_work'] = tile_bytes
            parts['column_partial'] = col_partial
        if sum(parts.values()) != expected_total:
            raise ValueError(f'UB buffer accounting mismatch for {kind}')
        buffers.extend(Allocation(kind + '.' + name, size) for name, size in parts.items())
    return buffers


def plan_tiles(schedule, budget=DEFAULT_UB_BYTES):
    budget = budget_bytes(budget)
    _validate_schedule(schedule)
    work = schedule.work_vectors if schedule.compact else max(schedule.work_vectors, schedule.middle_work_vectors)
    metadata = 0 if schedule.compact else 3 + schedule.persistent_vectors
    slots = 2 if schedule.prefetch else 1
    inputs = {
        'plain': 4 if schedule.compact else 5,
        'middle': 6 if schedule.compact else 7,
        'rescale': 5 if schedule.compact else 6,
    }
    tile_bytes, col_partial, allocations = _compute_allocations(schedule, work, metadata, slots, inputs)
    for name, count in allocations.items():
        if count > budget:
            return Rejection(name, count, budget, 'NTT tile/queue combination exceeds UB budget')
    buffers = _build_buffers(allocations, work, metadata, slots, inputs, tile_bytes, col_partial)
    return TilePlan(
        (schedule.rows, 256),
        slots,
        tuple(Allocation(k, v) for k, v in allocations.items()),
        'disjoint inputs, arithmetic workspace and output fit the UB budget',
        budget,
        work,
        metadata,
        tuple(inputs.items()),
        tuple(buffers),
    )
