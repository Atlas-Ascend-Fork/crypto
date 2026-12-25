# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Resource-checked tile sizes for the fixed NTT epilogue recipes.

Legacy layouts reserve columns, gather maps, and row-sum scratch. The compact
signed byte-major layout removes these ranges and keeps the finish output
disjoint from the arithmetic workspace reused by byte packing.
"""
import json

from .middle import generate as generate_middle
from .ntt import generate as generate_arithmetic
from .platform import DEFAULT_UB_BYTES
from .tiles import Rejection, TilePlan
from .ub import Schedule, plan_tiles


def generate(
    mode='dependency',
    *,
    hoist=True,
    lazy=True,
    prefetch=False,
    rows=8,
    signed=False,
    byte_major=False,
    legacy_abi=False,
    compact=False,
    budget=DEFAULT_UB_BYTES,
    planner=None,
):
    if not isinstance(rows, int) or isinstance(rows, bool) or rows not in (4, 8):
        raise ValueError('NTT tile rows must be 4 or 8')
    hoist = hoist and not signed
    result = generate_arithmetic(
        mode,
        hoist=hoist,
        lazy=lazy,
        prefetch=prefetch,
        signed=signed,
        byte_major=byte_major,
        legacy_abi=legacy_abi,
        compact=compact,
        budget=budget,
    )
    info = json.loads(result['ntt_schedule.json'])
    middle = json.loads(generate_middle(mode, hoist=hoist)['middle_schedule.json'])
    persistent = middle.get('preparation', {}).get('persistent_vectors', 0)
    middle_work = middle['scratch_vectors'] - 3 - persistent
    plan = (planner or plan_tiles)(
        Schedule(info['work_vectors'], middle_work, persistent, rows, compact, prefetch),
        budget,
    )
    if isinstance(plan, Rejection):
        raise ValueError(
            f'{plan.reason}: {plan.allocation} needs {plan.required_bytes} bytes, '
            f'budget {plan.budget}, excess {plan.excess_bytes}'
        )
    return render_tiles(plan, result, signed=signed, compact=compact, prefetch=prefetch)


def render_tiles(plan, arithmetic, *, signed=False, compact=False, prefetch=False):
    """Render an accepted allocation plan without recomputing its budget."""
    if not isinstance(plan, TilePlan) or plan.shape[1] != 256:
        raise ValueError('NTT renderer requires a 256-column TilePlan')
    result = dict(arithmetic)
    info = json.loads(result['ntt_schedule.json'])
    rows = plan.shape[0]
    allocations = {item.name: item.bytes for item in plan.allocations}
    result['ntt_schedule.h'] = f'#define TURBOFHE_NPU_NTT_ROWS {rows}\n' + result['ntt_schedule.h']
    info.update(
        signed_digits=signed,
        tile_rows=rows,
        input_slots=plan.input_slots,
        ub_allocations=allocations,
        ub_upper_bound=max(allocations.values()),
        scratch_vectors=plan.work_vectors,
        metadata_vectors=plan.metadata_vectors,
        input_vectors=dict(plan.input_vectors),
        extra_input_slot=4 if compact else 5,
        column_input_elements=0 if compact else rows * 256,
        partial_rows=0 if compact else 4,
    )
    if compact or prefetch:
        info.update(compact_layout=compact, prefetch=prefetch)
    result['ntt_schedule.json'] = json.dumps(info, indent=2, sort_keys=True) + '\n'
    return result
