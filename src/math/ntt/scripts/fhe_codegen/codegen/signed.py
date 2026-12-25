# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Exact signed-byte Cube reconstruction for the NTT's K <= 1024.

Inputs and folded weights are centered modulo q, then expanded in balanced
radix 256. Each signed INT32 partial sum has magnitude at most 2^24.
The assembled signed integer s satisfies abs(s) < 2^16 * q. Add q * 2^24
while reconstructing to make it positive without changing its residue.
"""
from .vector import Instruction, Program


def reconstruction(*, byte_major=False):
    instructions = []

    def op(name, opcode, *args, immediate=0):
        instructions.append(Instruction(name, opcode, args, immediate))
        return name

    raw = (
        [f'cube{i}' for i in range(4)]
        if byte_major
        else [op(f'raw{i}', 'gather', 'cube', 'offsets', immediate=4 * i) for i in range(4)]
    )
    biased = [
        op(f'biased{i}', 'add_scalar', raw[i], 'byteBias' if i < 3 else 'primeBiasHigh')
        for i in range(4)
    ]
    words = [biased[0]]
    for i in range(1, 4):
        carry = op(f'carry{i}', 'shr', words[-1], immediate=8)
        words.append(op(f'carried{i}', 'add', biased[i], carry))
    pieces = []
    for i in range(3):
        top = op(f'top{i}', 'shl', words[i], immediate=24)
        pieces.append(op(f'piece{i}', 'shr', top, immediate=24 - 8 * i))
    pieces.append(op('piece3', 'shl', words[3], immediate=24))
    op('hi', 'shr', words[3], immediate=8)
    low = op('lowPair', 'add', pieces[0], pieces[1])
    high = op('highPair', 'add', pieces[2], pieces[3])
    op('lo', 'add', low, high)
    cube_inputs = tuple(raw) if byte_major else ('cube',)
    return Program(
        cube_inputs + ('columns', 'offsets', 'colOffsets', 'correction'),
        tuple(instructions),
        ('lo', 'hi'),
        ('prime', 'byteBias', 'primeBiasHigh'),
    )
