# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Joint NTT Cube reconstruction, bounded Barrett and Shoup lowering.

The middle Shoup accepts the uncanonicalized Barrett remainder (< 2q).
Rescale can similarly consume original - remainder + 2q when 3q <= 2^32.
All arithmetic and carry chains are integer exact; no floating point estimates.
"""
from dataclasses import dataclass, replace
import json

from .bounded import multiply_high
from .middle import reconstruction
from .platform import DEFAULT_UB_BYTES, budget_bytes
from .selection import fast_paths
from .signed import reconstruction as signed_reconstruction
from .vector import (
    Instruction,
    Program,
    chunk_stages,
    emit_ascendc,
    factor_gather_scales,
    hoist_invariants,
    schedule,
)

_CANONICAL_HELPER = """struct NttScalarParams {
    uint32_t shift;
    uint32_t inverseShift;
    uint32_t reciprocalLow;
    uint32_t reciprocalHigh;
    uint32_t prime;
    uint32_t negativePrime;
    uint32_t byteBias;
    uint32_t primeBiasHigh;
};

template <uint32_t T>
__aicore__ inline void ntt_canonicalize_u32(
    AscendC::LocalTensor<int32_t> output, AscendC::LocalTensor<int32_t> scratch,
    const NttScalarParams& sp)
{
    AscendC::Adds(output, output, int32_t(sp.negativePrime), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::ShiftRight(
        scratch.template ReinterpretCast<uint32_t>(), output.template ReinterpretCast<uint32_t>(), uint32_t(31), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Muls(scratch, scratch, int32_t(sp.prime), T);
    litefhe_u32_vec::vector_barrier();
    AscendC::Add(output, output, scratch, T);
    litefhe_u32_vec::vector_barrier();
}
"""


def _append_high_product(ops, prefix, a, b_low, b_high, *, vector=False, bounded=False):
    bound = (1 << 31) if bounded else (1 << 32) - 1
    recipe = multiply_high(bound, bound)
    names = {'a': a, 'bLow': b_low, 'bHigh': b_high}
    for instruction in recipe.instructions:
        names[instruction.result] = prefix + instruction.result
        opcode = 'mul' if vector and instruction.opcode == 'mul_scalar' else instruction.opcode
        mapped = tuple(names.get(v, v) for v in instruction.inputs)
        ops.append(
            replace(
                instruction,
                result=names.get(instruction.result, instruction.result),
                opcode=opcode,
                inputs=mapped,
            )
        )
    return names.get('high', 'high')


def _append_canonical(op, name, source):
    difference = op(name + 'Difference', 'add_scalar', source, 'negativePrime')
    sign = op(name + 'Sign', 'shr', difference, immediate=31)
    restore = op(name + 'Restore', 'mul_scalar', sign, 'prime')
    return op(name, 'add', difference, restore)


def reconstruction_finish(kind, *, lazy=True, signed=False, byte_major=False):
    if not fast_paths():
        lazy = False
    if kind not in ('plain', 'middle', 'rescale'):
        raise ValueError('unsupported NTT finish kind')
    if byte_major and not signed:
        raise ValueError('byte-major NTT requires signed digits')
    base = signed_reconstruction(byte_major=byte_major) if signed else reconstruction()
    ops = list(base.instructions)
    vectors = list(base.inputs)
    scalars = [
        'shift', 'inverseShift', 'reciprocalLow', 'reciprocalHigh',
        'prime', 'negativePrime', 'byteBias', 'primeBiasHigh',
    ]

    def op(name, opcode, *args, immediate=0):
        ops.append(Instruction(name, opcode, args, immediate))
        return name

    low = op('shiftLow', 'shr_scalar', 'lo', 'shift')
    high = op('shiftHigh', 'shl_scalar', 'hi', 'inverseShift')
    z = op('z', 'add', low, high)
    quotient = _append_high_product(ops, 'barrett_', z, 'reciprocalLow', 'reciprocalHigh', bounded=True)
    product = op('quotientProduct', 'mul_scalar', quotient, 'prime')
    remainder = op('remainder', 'sub', 'lo', product)
    value = _append_canonical(op, 'reduced', remainder) if kind == 'plain' or not lazy else remainder
    if kind == 'middle':
        vectors += ['weights', 'shoups']
        top = op('shoupTop', 'shl', 'shoups', immediate=16)
        blo = op('shoupLow', 'shr', top, immediate=16)
        bhi = op('shoupHigh', 'shr', 'shoups', immediate=16)
        quotient = _append_high_product(ops, 'twiddle_', value, blo, bhi, vector=True)
        low = op('twiddleLow', 'mul', value, 'weights')
    elif kind == 'rescale':
        vectors += ['original']
        scalars += ['bias', 'weight', 'shoupLow', 'shoupHigh']
        difference = op('originalDifference', 'sub', 'original', value)
        source = op('rescaleSource', 'add_scalar', difference, 'bias')
        quotient = _append_high_product(ops, 'rescale_', source, 'shoupLow', 'shoupHigh')
        low = op('rescaleLow', 'mul_scalar', source, 'weight')
    if kind != 'plain':
        product = op('shoupProduct', 'mul_scalar', quotient, 'prime')
        remainder = op('shoupRemainder', 'sub', low, product)
        value = _append_canonical(op, 'canonical', remainder)
    return Program(tuple(vectors), tuple(ops), (value,), tuple(scalars))


def _tail_canonical_scratch(plan, storage):
    if len(plan.stages) < 4:
        return None
    tail = plan.stages[-4:]
    if any(len(stage) != 1 for stage in tail):
        return None
    s0, s1, s2, s3 = (stage[0] for stage in tail)
    out_slot = plan.slots.get(plan.program.outputs[0], -1)
    checks = (
        s0.opcode == 'add_scalar',
        s1.opcode == 'shr',
        s1.immediate == 31,
        s2.opcode == 'mul_scalar',
        s3.opcode == 'add',
        plan.slots.get(s0.result, -1) == out_slot,
        plan.slots.get(s3.result, -1) == out_slot,
        plan.slots.get(s1.result, -1) == plan.slots.get(s2.result, -1),
    )
    if all(checks):
        return storage.get(plan.slots.get(s1.result, -1))
    return None


def _build_finish_signature(kind, scalar_parameters):
    extra_vectors = ('weights', 'shoups') if kind == 'middle' else ('original',) if kind == 'rescale' else ()
    params = [
        ('AscendC::LocalTensor<int32_t>', 'work'),
        ('AscendC::LocalTensor<int32_t>', 'cube'),
        ('AscendC::LocalTensor<int32_t>', 'columns'),
        ('AscendC::LocalTensor<uint32_t>', 'offsets'),
        ('AscendC::LocalTensor<uint32_t>', 'colOffsets'),
        ('AscendC::LocalTensor<int32_t>', 'correction'),
        ('AscendC::LocalTensor<int32_t>', 'invariants'),
        ('AscendC::LocalTensor<int32_t>', 'output'),
    ]
    params += [('AscendC::LocalTensor<int32_t>', name) for name in extra_vectors]
    params += [('uint32_t', name) for name in scalar_parameters]
    signature = ',\n    '.join(f'{ty} {name}' for ty, name in params)
    call_args = ', '.join(name for _, name in params)
    return signature, call_args


def _phase_signature(kind, signed):
    params = [('AscendC::LocalTensor<int32_t>', 'work'), ('AscendC::LocalTensor<int32_t>', 'cube')]
    if not signed:
        params += [
            ('AscendC::LocalTensor<int32_t>', 'columns'),
            ('AscendC::LocalTensor<uint32_t>', 'offsets'),
            ('AscendC::LocalTensor<uint32_t>', 'colOffsets'),
            ('AscendC::LocalTensor<int32_t>', 'correction'),
            ('AscendC::LocalTensor<int32_t>', 'invariants'),
        ]
    params.append(('AscendC::LocalTensor<int32_t>', 'output'))
    if kind == 'middle':
        params += [('AscendC::LocalTensor<int32_t>', 'weights'), ('AscendC::LocalTensor<int32_t>', 'shoups')]
    params.append(('const NttScalarParams&', 'sp'))
    return ', '.join(f'{ty} {n}' for ty, n in params), ', '.join(n for _, n in params)


def _emit_finish_function(name, kind, signed, plan, bindings, storage, scalar_parameters):
    signature, _ = _build_finish_signature(kind, scalar_parameters)
    phase_sig, phase_args = _phase_signature(kind, signed)
    scalars_map = {n: f'sp.{n}' for n in plan.program.scalar_inputs}
    canon_scratch = _tail_canonical_scratch(plan, storage)
    stages = plan.stages[:-4] if canon_scratch else plan.stages
    helpers, calls, stage_offset = [], [], 0
    for idx, group in enumerate(chunk_stages(stages, max_lines=22)):
        body = emit_ascendc(
            plan, bindings, storage=storage, scalars=scalars_map, stages=group, start_index=stage_offset
        )
        helpers.append(
            f'template <uint32_t T>\n'
            f'__aicore__ inline void ntt_finish_{name}_p{idx}({phase_sig})\n'
            f'{{\n{body}\n}}\n'
        )
        calls.append(f'    ntt_finish_{name}_p{idx}<T>({phase_args});')
        stage_offset += len(group)
    if canon_scratch:
        calls.append(f'    ntt_canonicalize_u32<T>(output, {canon_scratch}, sp);')
    sp_init = (
        '    const NttScalarParams sp{shift, inverseShift, reciprocalLow, reciprocalHigh, '
        'prime, negativePrime, byteBias, primeBiasHigh};\n'
    )
    unused_sup = (
        '    (void)columns; (void)offsets; (void)colOffsets; (void)correction; (void)invariants;\n'
        if signed
        else ''
    )
    wrapper = (
        f'template <uint32_t T>\n'
        f'__aicore__ inline void ntt_finish_{name}(\n    {signature})\n'
        f'{{\n{unused_sup}{sp_init}' + '\n'.join(calls) + '\n}\n'
    )
    return ''.join(helpers) + wrapper


@dataclass(frozen=True)
class _RecipeOptions:
    mode: str
    hoist: bool
    signed: bool
    byte_major: bool
    legacy_abi: bool


@dataclass(frozen=True)
class _HoistState:
    prefix: object
    prepared: object
    escaping: list


def _build_recipe_entry(name, kind, use_lazy, opts, hoist_state):
    raw_program = reconstruction_finish(kind, lazy=use_lazy, signed=opts.signed, byte_major=opts.byte_major)
    program = factor_gather_scales(raw_program, ('columns',))
    scalar_parameters = program.scalar_inputs
    if opts.legacy_abi:
        additional = {'byteBias', 'primeBiasHigh'}
        scalar_parameters = tuple(n for n in scalar_parameters if n not in additional)
    if opts.hoist and not opts.signed:
        exported, program = hoist_invariants(program, ('columns', 'colOffsets'))
        if exported != hoist_state.prefix:
            raise ValueError('hoisted column preparation prefix mismatch')
    plan = schedule(program, mode=opts.mode)
    output = plan.slots.get(program.outputs[0], 0)
    others = [v for v in range(plan.vectors) if v != output]
    storage = {slot: f'work[{i} * T]' for i, slot in enumerate(others)}
    storage[output] = 'output'
    bindings = {n: n for n in program.inputs}
    if opts.byte_major:
        bindings.update({f'cube{i}': f'cube[{i} * T]' for i in range(4)})
    if hoist_state.prepared and not opts.signed:
        esc = hoist_state.escaping
        prep = hoist_state.prepared
        bindings.update({n: f'invariants[{esc.index(prep.slots.get(n, 0))} * T]' for n in hoist_state.prefix.outputs})
    code = _emit_finish_function(name, kind, opts.signed, plan, bindings, storage, scalar_parameters)
    meta = {
        'kind': name,
        'instructions': sum(map(len, plan.stages)),
        'barriers': len(plan.stages),
        'vectors': plan.vectors,
        'slots': plan.slots,
        'storage': storage,
    }
    return len(others), code, meta


def _compute_ub_bound(work, base_vectors, escaping_count, compact, prefetch, budget):
    if compact:
        ub = (work + 6 + 1 + 1) * 4096
    else:
        ub = (max(work, base_vectors) + 3 + escaping_count + 7 + 1) * 4096 + 5120
    if prefetch:
        ub += (6 if compact else 7) * 4096
    if ub > budget_bytes(budget):
        raise ValueError('NTT schedule exceeds the 192 KiB UB budget')
    return ub


def _render_ntt_outputs(work, lazy, signed, byte_major, compact, prefetch, hoist, ub, functions, metadata):
    header = (
        '// Generated by scripts/codegen/ntt.py; do not edit.\n'
        '#pragma once\n'
        '#include "middle_schedule.h"\n'
        '#include "ntt_representation_config.h"\n'
        'namespace turbofhe_npu {\n'
        f'constexpr uint32_t ntt_work_vectors = {work};\n'
        f"constexpr bool ntt_lazy_enabled = {'true' if lazy else 'false'};\n"
        f'{_CANONICAL_HELPER}'
        f"{''.join(functions)}"
        '} // namespace turbofhe_npu\n'
    )
    if compact:
        header = '#define TURBOFHE_NPU_NTT_COMPACT 1\n' + header
    if prefetch:
        header = '#define TURBOFHE_NPU_NTT_PREFETCH 1\n' + header
    rep_cfg = (
        '#pragma once\n'
        'namespace turbofhe_npu {\n'
        f'constexpr bool ntt_signed_digits = {str(signed).lower()};\n'
        f'constexpr bool ntt_byte_major = {str(byte_major).lower()};\n'
        '}\n'
    )
    meta_json = json.dumps(
        {
            'lazy': lazy,
            'hoisted': hoist,
            'signed_digits': signed,
            'byte_major': byte_major,
            'work_vectors': work,
            'ub_upper_bound': ub,
            'plans': metadata,
        },
        indent=2,
        sort_keys=True,
    )
    return {
        'ntt_schedule.h': header,
        'ntt_representation_config.h': rep_cfg,
        'ntt_schedule.json': meta_json + '\n',
    }


def generate(
    mode='dependency',
    *,
    hoist=True,
    lazy=True,
    signed=False,
    byte_major=False,
    legacy_abi=False,
    compact=False,
    prefetch=False,
    budget=DEFAULT_UB_BYTES,
    include_rescale=False,
):
    if legacy_abi and (signed or byte_major):
        raise ValueError('legacy NTT ABI requires the original unsigned representation')
    if compact and not (signed and byte_major):
        raise ValueError('compact NTT layout requires signed digits and byte-major input')
    hoist = hoist and not signed
    base = factor_gather_scales(reconstruction(), ('columns',))
    prefix, _ = hoist_invariants(base, ('columns', 'colOffsets')) if hoist else (None, base)
    prepared = schedule(prefix, mode=mode) if prefix else None
    escaping = sorted({prepared.slots.get(v, 0) for v in prefix.outputs}) if prepared else []

    specs = [('plain', 'plain', lazy), ('middle', 'middle', lazy)]
    if include_rescale:
        specs += [('rescale', 'rescale', lazy), ('rescale_canonical', 'rescale', False)]

    opts = _RecipeOptions(mode, hoist, signed, byte_major, legacy_abi)
    hoist_state = _HoistState(prefix, prepared, escaping)
    functions, metadata, work = [], [], 7
    for name, kind, use_lazy in specs:
        needed, code, meta = _build_recipe_entry(name, kind, use_lazy, opts, hoist_state)
        work = max(work, needed)
        functions.append(code)
        metadata.append(meta)

    ub = _compute_ub_bound(work, schedule(base).vectors, len(escaping), compact, prefetch, budget)
    return _render_ntt_outputs(work, lazy, signed, byte_major, compact, prefetch, hoist, ub, functions, metadata)
