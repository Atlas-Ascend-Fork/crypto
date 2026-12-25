# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Range-guarded, exact lowering of uint32 scalar multiply-high.

Bounds are caller obligations, not observations of sampled input values.
CRT's normalized quotient bound selects the 16-bit form only under the
integer guard emitted by its recipe. Other inputs keep the full carry chain.
"""
from .selection import fast_paths
from .vector import Instruction, Program


def _is_uint32(value):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < (1 << 32)


def _emit_wide_multiply_high(op, maximum_a, maximum_b):
    top = op('top', 'shl', 'a', immediate=16)
    low = op('low', 'shr', top, immediate=16)
    high = op('upper', 'shr', 'a', immediate=16)
    p00 = op('p00', 'mul_scalar', low, 'bLow')
    p01 = op('p01', 'mul_scalar', low, 'bHigh')
    p10 = op('p10', 'mul_scalar', high, 'bLow')
    p11 = op('p11', 'mul_scalar', high, 'bHigh')
    carry = op('carry', 'shr', p00, immediate=16)
    limit = 1 << 31
    if maximum_a <= limit and maximum_b <= limit:
        cross = op('cross', 'add', p01, p10)
        merged = op('merged', 'add', cross, carry)
        upper = op('upperCarry', 'shr', merged, immediate=16)
        op('high', 'add', p11, upper)
        return
    # Full uint32 operands need separate cross-term carries.
    cross = op('cross', 'add', p10, carry)
    cross_top = op('crossTop', 'shl', cross, immediate=16)
    cross_low = op('crossLow', 'shr', cross_top, immediate=16)
    upper = op('crossHigh', 'shr', cross, immediate=16)
    merged = op('merged', 'add', p01, cross_low)
    upper_carry = op('upperCarry', 'shr', merged, immediate=16)
    total = op('total', 'add', p11, upper)
    op('high', 'add', total, upper_carry)


def multiply_high(maximum_a, maximum_b):
    if not _is_uint32(maximum_a) or not _is_uint32(maximum_b):
        raise ValueError('multiply-high bounds must be uint32')
    if not fast_paths():
        maximum_a = (1 << 32) - 1
        maximum_b = (1 << 32) - 1
    ops = []

    def op(name, opcode, *args, immediate=0):
        ops.append(Instruction(name, opcode, args, immediate))
        return name

    if maximum_a <= 65535:
        # a * bLow and a * bHigh + high16(a * bLow) both fit uint32.
        p0 = op('p0', 'mul_scalar', 'a', 'bLow')
        p1 = op('p1', 'mul_scalar', 'a', 'bHigh')
        carry = op('carry', 'shr', p0, immediate=16)
        cross = op('cross', 'add', p1, carry)
        op('high', 'shr', cross, immediate=16)
    else:
        _emit_wide_multiply_high(op, maximum_a, maximum_b)
    return Program(('a',), tuple(ops), ('high',), ('bLow', 'bHigh'))


def crt_short_quotient(q, sources):
    """Integer proof for one Barrett correction with a 16-bit quotient input."""
    if not 1 < q < (1 << 31) or not 1 <= sources <= 24:
        raise ValueError('CRT requires 1 < q < 2^31 and 1..24 source moduli')
    shift = q.bit_length() - 1
    z_max = (4 * sources * 255 * (q - 1)) >> shift
    return z_max <= 65535 and ((q - (1 << shift)) << 32) >= q * z_max
