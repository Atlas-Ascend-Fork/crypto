# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compact the OpenSSL oracle's raw C++ header without regenerating any vectors."""
import argparse
import re
from pathlib import Path

FIELDS = ('key', 'signature', 'id', 'message', 'za', 'digest')
HEX_FIELD = r'\s*(?:"[0-9a-f]*"\s*)+,'
ROW = re.compile(r'\s*\{(' + HEX_FIELD * len(FIELDS) + r'\s*(?:true|false))\s*\},')


def read_rows(body):
    rows = []
    while body.strip():
        match = ROW.match(body)
        if match is None:
            raise ValueError('unexpected raw fixture row')
        fields = match[1].split(',')
        rows.append([''.join(re.findall(r'"([0-9a-f]*)"', s)) for s in fields[:-1]] + [fields[-1].strip()])
        body = body[match.end():]
    return rows


def literal(name, value):
    lines = [f'inline constexpr char {name}[] =']
    for i in range(0, len(value), 112):
        end = i + 112
        lines.append(f'    "{value[i:end]}"')
    lines[-1] += ';'
    return lines


def values_for_field(name, values):
    names = {}
    constants = []
    tails = {}
    for value in values:
        if len(value) > 2:
            tails.setdefault(value[2:], []).append(value)
    for i, value in enumerate(values):
        if value == '':
            names[value] = '""'
            continue
        label = f'{name.upper()}_{i}'
        prefix, tail = value[:2], value[2:]
        aliases = tails.get(tail, [])
        if len(aliases) > 1:
            tail_name = f'{name.upper()}_SUFFIX_{values.index(aliases[0])}'
            if value == aliases[0]:
                constants.extend(literal(tail_name, tail))
            constants.append(f'inline constexpr auto {label} = '
                             f"WithFirstByte('{prefix[0]}', '{prefix[1]}', {tail_name});")
            names[value] = f'{label}.data()'
        else:
            constants.extend(literal(label, value))
            names[value] = label
    return names, constants


def compact(header):
    prologue, rest = header.split('struct MessageFixture', 1)
    _, body = rest.split('MESSAGE_FIXTURES', 1)
    row_data = body.split('{', 1)[1].rsplit('};', 1)[0]
    rows = read_rows(row_data)
    output = [prologue.rstrip(), '#include <array>', '', 'namespace message_fixture_data {',
              '// Altered IDs and messages share every byte after the first with the baseline.',
              'template <std::size_t N>',
              'constexpr std::array<char, N + 2> WithFirstByte(char high, char low, const char (&tail)[N])',
              '{', '    std::array<char, N + 2> hex{high, low};',
              '    for (std::size_t i = 0; i < N; ++i) {', '        hex[i + 2] = tail[i];', '    }',
              '    return hex;', '}']
    refs = []
    for i, field in enumerate(FIELDS):
        names, constants = values_for_field(field, list(dict.fromkeys(row[i] for row in rows)))
        refs.append(names)
        output.extend(['', *constants])
    output.extend(['} // namespace message_fixture_data', '', 'struct MessageFixture {',
                   '    const char *key, *signature, *id, *message, *za, *digest;', '    bool valid;', '};',
                   '', 'inline constexpr MessageFixture MESSAGE_FIXTURES[] = {'])
    for row in rows:
        args = ', '.join('message_fixture_data::' + ref[value] if value else '""'
                         for ref, value in zip(refs, row))
        output.append(f'    {{{args}, {row[-1]}}},')
    return '\n'.join([*output, '};', '#endif', ''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_header', type=Path)
    parser.add_argument('output_header', type=Path)
    args = parser.parse_args()
    args.output_header.write_text(compact(args.raw_header.read_text()))
