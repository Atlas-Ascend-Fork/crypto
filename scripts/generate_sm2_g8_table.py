#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate/check the public fixed-base point data shared by G4 and G8.

Each fragment holds one G8 window, in X[8],Y[8] little-endian words for each
nonzero digit. Digits 1..15 and 16,32,..,240 form the two corresponding G4 windows.
"""
import argparse
import hashlib
import logging
from pathlib import Path
import re
import struct

P = int('FFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF00000000FFFFFFFFFFFFFFFF', 16)
A = P - 3
B = int('28E9FA9E9D9F5E344D5A9E4BCF6509A7F39789F515AB8F92DDBCBD414D940E93', 16)
G = (int('32C4AE2C1F1981195F9904466A39C9948FE30BBFF2660BE1715A4589334C74C7', 16),
     int('BC3736A2F4F6779C59BDCEE36B692153D0A9877CC62A474002DF32E52139F0A0', 16))
WINDOWS = 32
POINT_WORDS = 16
WINDOW_WORDS = 255 * POINT_WORDS


def add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    x, y = a
    u, v = b
    if x == u:
        if (y + v) % P == 0:
            return None
        slope = (3 * x * x + A) * pow(2 * y, -1, P) % P
    else:
        slope = (v - y) * pow((u - x) % P, -1, P) % P
    z = (slope * slope - x - u) % P
    return z, (slope * (x - z) - y) % P


def generate():
    words = []
    base = G
    for _ in range(32):
        point = None
        for _ in range(255):
            point = add(point, base)
            if point is None:
                raise ValueError('unexpected infinity')
            x, y = point
            if (y * y - x * x * x - A * x - B) % P:
                raise ValueError('off-curve generated point')
            words.extend((value >> (32 * j)) & 0xffffffff for value in point for j in range(8))
        for _ in range(8):
            base = add(base, base)
    return words


PROLOGUE = (
    '/**\n'
    ' * Copyright (c) 2026 Huawei Technologies Co., Ltd.\n'
    ' * This program is free software, you can redistribute it and/or modify it under the terms and conditions of\n'
    ' * CANN Open Software License Agreement Version 2.0 (the "License").\n'
    ' * Please refer to the License for details. You may not use this file except in compliance with the License.\n'
    ' * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,\n'
    ' * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.\n'
    ' * See LICENSE in the root of the software repository for the full text of the License.\n'
    ' */\n'
    '// Generated public SM2 points; regenerate with scripts/generate_sm2_g8_table.py.\n'
)


def render_window(chunk):
    lines = [PROLOGUE]
    for digit in range(1, 256):
        begin = (digit - 1) * POINT_WORDS
        end = begin + POINT_WORDS
        macro = 'CANN_SM2_SHARED_POINT' if digit < 16 or digit % 16 == 0 else 'CANN_SM2_G8_ONLY_POINT'
        lines.append(macro + '(' + ', '.join(f'0x{x:08x}U' for x in chunk[begin:end]) + ')\n')
    return ''.join(lines)


def check_or_write(path, text, write):
    if write:
        path.write_text(text)
    elif path.read_text() != text:
        raise ValueError(f'generated fragment differs: {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='explicitly regenerate public data fragments')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    folder = root / 'src/algorithms/signature/sm2/op_host/g8_data'
    words = generate()
    if len(words) != WINDOWS * WINDOW_WORDS:
        raise ValueError('table size')
    if args.write:
        folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f'window{i:02d}.inc' for i in range(WINDOWS)]
    includes = PROLOGUE + ''.join(f'#include "{path.name}"\n' for path in paths)
    check_or_write(folder / 'windows.inc', includes, args.write)
    for i, path in enumerate(paths):
        begin = i * WINDOW_WORDS
        end = begin + WINDOW_WORDS
        check_or_write(path, render_window(words[begin:end]), args.write)
    actual = [int(x, 16) for path in paths for x in re.findall(r'0x([0-9a-f]{8})U', path.read_text())]
    if actual != words:
        raise ValueError('table word mismatch')
    logging.info(
        '8160 public points, 130560 uint32 words, SHA256 LE bytes: %s',
        hashlib.sha256(struct.pack('<130560I', *words)).hexdigest(),
    )


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
