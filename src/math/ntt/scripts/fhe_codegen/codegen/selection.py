# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""The measured execution bundle and its canonical fallback.

This bundle retains the historical arithmetic/layout coupling. Its individual
members have not been assigned independent marginal gains by this refactor.
"""
import os

_frozen = None

_LAYERED_PREFIX = (
    '#ifndef TURBOFHE_NPU_EXECUTION_FAST_PATHS\n'
    '#if __has_include("layered_options.h")\n'
    '#include "layered_options.h"\n'
    '#else\n'
    '#define TURBOFHE_NPU_EXECUTION_FAST_PATHS 1\n'
    '#endif\n'
    '#endif\n'
)


def freeze(value):
    global _frozen
    if _frozen is not None and _frozen != value:
        raise RuntimeError('native execution bundle cannot change after enable')
    _frozen = bool(value)


def fast_paths():
    value = os.environ.get('TURBOFHE_NPU_EXECUTION_FAST_PATHS', '1')
    if value not in ('0', '1'):
        raise ValueError('TURBOFHE_NPU_EXECUTION_FAST_PATHS must be 0 or 1')
    if _frozen is not None and (value == '1') != _frozen:
        raise RuntimeError('native execution bundle cannot change after enable; start a fresh process')
    return value == '1'


def _step_native_choice(line, choices, stack, active, result):
    token = line.strip()
    if token.startswith('#if ') and token[4:] in choices:
        key = token[4:]
        stack.append((key, active))
        return active and bool(choices.get(key, False))
    if token.startswith('#else // ') and token[9:] in choices:
        key = token[9:]
        if not stack or stack[-1][0] != key:
            raise ValueError('unmatched native choice alternative')
        return stack[-1][1] and not bool(choices.get(key, False))
    if token.startswith('#endif // ') and token[10:] in choices:
        key = token[10:]
        if not stack or stack[-1][0] != key:
            raise ValueError('unmatched native choice end')
        _, prev_active = stack.pop()
        return prev_active
    if active:
        result.append(line)
    return active


def select_native(text, enabled=None):
    """Project only our choice markers, leaving SDK preprocessor syntax intact."""
    text = text.removeprefix(_LAYERED_PREFIX)
    enabled = fast_paths() if enabled is None else enabled
    choices = {'TURBOFHE_NPU_EXECUTION_FAST_PATHS': enabled}
    for candidate in ('CRT_GARNER', 'GROUPED_CANDIDATES'):
        choices['TURBOFHE_NPU_CANDIDATE_' + candidate] = False
    stack, active, result = [], True, []
    for line in text.splitlines(keepends=True):
        active = _step_native_choice(line, choices, stack, active, result)
    if stack:
        raise ValueError('unterminated native choice')
    return ''.join(result)
