# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Small SSA IR for exact uint32 vector instructions in disjoint UB tiles.

All results have one tile of elements. Arithmetic wraps modulo 2^32; shifts
are logical. External inputs are immutable and must not alias the work buffer.
Stages contain independent instructions, with a PIPE_V barrier between stages.
"""
from collections import Counter
from dataclasses import dataclass
import re

from .selection import fast_paths

_NAME_RE = re.compile(r'[A-Za-z][A-Za-z0-9_]*')
_OP_KINDS = {
    'gather': 'vv',
    'gather_offset': 'vvs',
    'add': 'vv',
    'sub': 'vv',
    'mul': 'vv',
    'muls': 'v',
    'shl': 'v',
    'shr': 'v',
    'mul_scalar': 'vs',
    'add_scalar': 'vs',
    'shl_scalar': 'vs',
    'shr_scalar': 'vs',
    'and': 'vv',
    'or': 'vv',
    'not': 'v',
}


def _is_strict_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_instruction(op, names, scalar_inputs):
    if not _NAME_RE.fullmatch(op.result) or op.result in names:
        raise ValueError('vector results must have distinct valid SSA names')
    signature = _OP_KINDS.get(op.opcode)
    if signature is None or len(op.inputs) != len(signature):
        raise ValueError('unsupported vector instruction')
    if any(value not in names for value in op.inputs):
        raise ValueError('vector operand used before definition')
    if any((value in scalar_inputs) != (kind == 's') for value, kind in zip(op.inputs, signature)):
        raise ValueError('vector/scalar operand type mismatch')
    if not _is_strict_int(op.immediate):
        raise ValueError('vector immediate must be an integer')
    _validate_immediate(op.opcode, op.immediate)


def _validate_immediate(opcode, immediate):
    if opcode in ('shl', 'shr') and not 0 <= immediate < 32:
        raise ValueError('logical shift must be in [0, 31]')
    if opcode in ('gather', 'gather_offset') and (immediate < 0 or immediate % 4 != 0):
        raise ValueError('uint32 gather byte offset must be nonnegative and aligned')
    if opcode == 'muls' and not -(1 << 31) <= immediate < (1 << 31):
        raise ValueError('Muls immediate must fit int32')
    if opcode not in ('gather', 'gather_offset', 'muls', 'shl', 'shr') and immediate:
        raise ValueError('instruction has no immediate')


@dataclass(frozen=True)
class Instruction:
    result: str
    opcode: str
    inputs: tuple[str, ...]
    immediate: int = 0


@dataclass(frozen=True)
class Program:
    inputs: tuple[str, ...]
    instructions: tuple[Instruction, ...]
    outputs: tuple[str, ...]
    scalar_inputs: tuple[str, ...] = ()

    def validate(self):
        all_inputs = self.inputs + self.scalar_inputs
        names = set(all_inputs)
        if len(names) != len(all_inputs) or not self.outputs:
            raise ValueError('distinct inputs and nonempty outputs required')
        for name in all_inputs:
            if not _NAME_RE.fullmatch(name):
                raise ValueError('invalid vector value name')
        for op in self.instructions:
            _validate_instruction(op, names, self.scalar_inputs)
            names.add(op.result)
        if any(value not in names or value in all_inputs for value in self.outputs):
            raise ValueError('outputs must name instruction results')


def _validate_stage_op(op, definitions, available, physical, slots, vectors, ext_inputs, writers, readers):
    if definitions.get(op.result) != op or op.result in available:
        raise ValueError('missing or duplicate scheduled instruction')
    if any(value not in available for value in op.inputs):
        raise ValueError('unsatisfied vector dependency')
    slot = slots.get(op.result, -1)
    if not 0 <= slot < vectors or slot in writers:
        raise ValueError('invalid allocation or WAW hazard')
    writers[slot] = op.result
    for value in op.inputs:
        if value in ext_inputs:
            continue
        source = slots.get(value, -1)
        if physical.get(source) != value:
            raise ValueError('live vector value was overwritten')
        readers.setdefault(source, set()).add(op.result)
        if source == slot and op.opcode in ('gather', 'gather_offset'):
            raise ValueError('Gather cannot overwrite its input')


@dataclass(frozen=True)
class Schedule:
    program: Program
    stages: tuple[tuple[Instruction, ...], ...]
    slots: dict[str, int]
    vectors: int

    def validate(self):
        """Independently check RAW order, live values and physical WAR/WAW hazards."""
        self.program.validate()
        definitions = {op.result: op for op in self.program.instructions}
        ext_inputs = set(self.program.inputs + self.program.scalar_inputs)
        available = set(ext_inputs)
        physical = {}
        for stage in self.stages:
            writers, readers = {}, {}
            for op in stage:
                _validate_stage_op(
                    op, definitions, available, physical, self.slots, self.vectors, ext_inputs, writers, readers
                )
            for slot, result in writers.items():
                if readers.get(slot, set()) - {result}:
                    raise ValueError('WAR hazard inside vector stage')
            physical.update(writers)
            available.update(op.result for op in stage)
        if any(physical.get(self.slots.get(value, -1)) != value for value in self.program.outputs):
            raise ValueError('missing or overwritten vector output')


def schedule(program, *, mode='dependency', reuse=True, max_parallelism=None):
    """Eliminate dead values, schedule dependencies, then allocate UB lifetimes.

    An input slot can be reused within a stage only by its sole last consumer and
    only for instructions supporting exact in-place operation. Other reuse waits
    until the next barrier. The independent verifier checks the physical schedule.
    """
    program.validate()
    if mode not in ('dependency', 'serial'):
        raise ValueError('vector schedule must be dependency or serial')
    if max_parallelism is not None and (not _is_strict_int(max_parallelism) or max_parallelism < 1):
        raise ValueError('vector parallelism must be a positive integer')
    needed = set(program.outputs)
    live = []
    for op in reversed(program.instructions):
        if op.result in needed:
            live.append(op)
            needed.update(op.inputs)
    live.reverse()
    depth = dict.fromkeys(program.inputs + program.scalar_inputs, -1)
    stages = []
    for op in live:
        level = len(stages) if mode == 'serial' else 1 + max(depth.get(v, -1) for v in op.inputs)
        while len(stages) <= level:
            stages.append([])
        stages[level].append(op)
        depth[op.result] = level
    if max_parallelism is not None:
        chunked = []
        for stage in stages:
            for i in range(0, len(stage), max_parallelism):
                chunked.append(stage[i:i + max_parallelism])
        stages = chunked
    return allocate_stages(program, stages, reuse=reuse)


def _find_replaceable_slot(op, slots, last, consumers, level, reuse):
    if not reuse or op.opcode in ('gather', 'gather_offset'):
        return None
    for value in op.inputs:
        if value in slots and last.get(value, -1) == level and consumers.get(value, 0) == 1:
            return slots.get(value)
    return None


def allocate_stages(program, stages, *, reuse=True):
    """Allocate an explicit dependency-valid stage order; verify all hazards."""
    depth = dict.fromkeys(program.inputs + program.scalar_inputs, -1)
    for level, stage in enumerate(stages):
        for op in stage:
            depth[op.result] = level
    last = dict(depth)
    for level, stage in enumerate(stages):
        for op in stage:
            for value in op.inputs:
                last[value] = max(last.get(value, -1), level)
    for value in program.outputs:
        last[value] = len(stages)

    slots, resident, free, vectors = {}, {}, set(), 0
    for level, stage in enumerate(stages):
        consumers = Counter(value for op in stage for value in set(op.inputs))
        for op in stage:
            slot = _find_replaceable_slot(op, slots, last, consumers, level, reuse)
            if slot is None and reuse and free:
                slot = min(free)
                free.remove(slot)
            elif slot is None:
                slot = vectors
                vectors += 1
            slots[op.result] = slot
            resident[slot] = op.result
        for slot, value in list(resident.items()):
            if last.get(value, -1) <= level:
                del resident[slot]
                free.add(slot)
    result = Schedule(program, tuple(tuple(stage) for stage in stages), slots, vectors)
    result.validate()
    return result


def _allocate_shared_scale(shared, names, instructions, source, immediate):
    key = (source, immediate)
    if key in shared:
        return shared.get(key)
    index = len(shared)
    while f'tableScale{index}' in names:
        index += 1
    scaled_name = f'tableScale{index}'
    shared[key] = scaled_name
    names.add(scaled_name)
    instructions.append(Instruction(scaled_name, 'muls', (source,), immediate))
    return scaled_name


def factor_gather_scales(program, tile_inputs):
    """Share scale-before-gather for fully initialized, one-tile input tables.

    Wrapping scalar multiplication commutes with an in-bounds Gather. Restricting
    the source extent to one tile is necessary: the normal emitter scales T lanes,
    whereas some Gather sources (such as Cube output) contain several tiles.
    """
    program.validate()
    if not set(tile_inputs) <= set(program.inputs):
        raise ValueError('tile inputs must belong to the program')
    definitions = {op.result: op for op in program.instructions}
    names = set(program.inputs) | set(definitions)
    shared, instructions = {}, []
    for op in program.instructions:
        parent = definitions.get(op.inputs[0]) if op.opcode == 'muls' else None
        if parent and parent.opcode == 'gather' and parent.inputs[0] in tile_inputs:
            source, offsets = parent.inputs
            scaled = _allocate_shared_scale(shared, names, instructions, source, op.immediate)
            op = Instruction(op.result, 'gather', (scaled, offsets), parent.immediate)
        instructions.append(op)
    result = Program(program.inputs, tuple(instructions), program.outputs, program.scalar_inputs)
    result.validate()
    return result


def hoist_invariants(program, invariant_inputs):
    """Split pure instructions depending only on inputs stable in a caller scope.

    The caller must refresh the prepared values whenever that scope changes. This
    pass neither assumes that GM inputs are globally constant nor moves any load.
    The body must retain variant outputs; all-invariant outputs need a different
    caller materialization contract.
    """
    program.validate()
    invariant = set(invariant_inputs)
    if not invariant <= set(program.inputs + program.scalar_inputs):
        raise ValueError('invariant inputs must belong to the program')
    prepared, body = [], []
    for op in program.instructions:
        if set(op.inputs) <= invariant:
            prepared.append(op)
            invariant.add(op.result)
        else:
            body.append(op)
    if invariant.intersection(program.outputs):
        raise ValueError('hoisting requires variant program outputs')
    used = {value for op in body for value in op.inputs}
    exports = tuple(op.result for op in prepared if op.result in used)
    if not exports:
        return None, program
    prefix = Program(
        tuple(v for v in program.inputs if v in invariant),
        tuple(prepared),
        exports,
        tuple(v for v in program.scalar_inputs if v in invariant),
    )
    body = Program(
        tuple(v for v in program.inputs if v in used) + exports,
        tuple(body),
        program.outputs,
        tuple(v for v in program.scalar_inputs if v in used),
    )
    prefix.validate()
    body.validate()
    return prefix, body


def _format_op_call(op, tensor, scalars, length):
    dst = tensor(op.result)
    if op.opcode == 'gather':
        a, b = op.inputs
        return f'Gather({dst}, {tensor(a)}, {tensor(b, True)}, uint32_t({op.immediate}), {length})'
    if op.opcode == 'gather_offset':
        a, b, base = op.inputs
        base_expr = scalars.get(base, base)
        return f'Gather({dst}, {tensor(a)}, {tensor(b, True)}, uint32_t({base_expr} + {op.immediate}), {length})'
    if op.opcode in ('add', 'sub', 'mul'):
        a, b = op.inputs
        op_name = {'add': 'Add', 'sub': 'Sub', 'mul': 'Mul'}.get(op.opcode, 'Add')
        return f'{op_name}({dst}, {tensor(a)}, {tensor(b)}, {length})'
    if op.opcode in ('and', 'or', 'not'):
        op_name = {'and': 'And', 'or': 'Or', 'not': 'Not'}.get(op.opcode, 'And')
        args = [f'{v}.template ReinterpretCast<uint16_t>()' for v in (dst, *(tensor(a) for a in op.inputs))]
        return op_name + '(' + ', '.join(args) + f', 2 * {length})'
    return _format_scalar_or_shift_call(op, tensor, scalars, length)


def _format_scalar_or_shift_call(op, tensor, scalars, length):
    dst = tensor(op.result)
    if op.opcode in ('mul_scalar', 'add_scalar'):
        a, b = op.inputs
        op_name = 'Muls' if op.opcode == 'mul_scalar' else 'Adds'
        return f'{op_name}({dst}, {tensor(a)}, int32_t({scalars.get(b, b)}), {length})'
    if op.opcode in ('shl_scalar', 'shr_scalar'):
        a, b = op.inputs
        op_name = 'ShiftLeft' if op.opcode == 'shl_scalar' else 'ShiftRight'
        return f'{op_name}({tensor(op.result, True)}, {tensor(a, True)}, uint32_t({scalars.get(b, b)}), {length})'
    if op.opcode == 'muls':
        return f'Muls({dst}, {tensor(op.inputs[0])}, int32_t({op.immediate}), {length})'
    op_name = 'ShiftLeft' if op.opcode == 'shl' else 'ShiftRight'
    return f'{op_name}({tensor(op.result, True)}, {tensor(op.inputs[0], True)}, uint32_t({op.immediate}), {length})'


def _emit_stage_list(stages, tensor, scalars, length, start_index=0):
    lines = []
    use_fast = fast_paths()
    for offset, stage in enumerate(stages):
        lines.append(f'    // Stage {start_index + offset}: {len(stage)} independent vector instructions.')
        for op in stage:
            lines.append('    AscendC::' + _format_op_call(op, tensor, scalars, length) + ';')
            if not use_fast:
                lines.append('    litefhe_u32_vec::vector_barrier();')
        if use_fast:
            lines.append('    litefhe_u32_vec::vector_barrier();')
    return '\n'.join(lines)


def _prepare_emit_context(plan, bindings, storage, scalars, length):
    plan.validate()
    if not _NAME_RE.fullmatch(length):
        raise ValueError('vector length must name an unsigned lane count')
    if set(bindings) != set(plan.program.inputs):
        raise ValueError('every external vector input needs a binding')
    scalars = {} if scalars is None else scalars
    if set(scalars) != set(plan.program.scalar_inputs):
        raise ValueError('every external scalar input needs a binding')
    if storage is None:
        storage = {slot: f'work[{slot} * T]' for slot in range(plan.vectors)}
    if set(storage) != set(range(plan.vectors)) or len(set(storage.values())) != plan.vectors:
        raise ValueError('each physical vector slot needs a distinct storage binding')

    def tensor(value, unsigned=False):
        base = bindings.get(value) if value in bindings else storage.get(plan.slots.get(value, -1), '')
        return base + '.template ReinterpretCast<uint32_t>()' if unsigned else base

    return tensor, scalars


def emit_ascendc(plan, bindings, *, storage=None, scalars=None, length='T', stages=None, start_index=0):
    """Emit a straight-line schedule; callers provide immutable LocalTensor views."""
    tensor, resolved_scalars = _prepare_emit_context(plan, bindings, storage, scalars, length)
    chosen = plan.stages if stages is None else stages
    return _emit_stage_list(chosen, tensor, resolved_scalars, length, start_index=start_index)


def chunk_stages(stages, max_lines=22):
    """Split schedule stages into small groups so emitted C++ helpers stay under 50 NBNC lines."""
    chunks, current, current_lines = [], [], 0
    for stage in stages:
        # Each stage emits len(stage) instructions (some may wrap to 2 lines) + 1 barrier.
        est = len(stage) * 2 + 1
        if current and current_lines + est > max_lines:
            chunks.append(current)
            current, current_lines = [], 0
        current.append(stage)
        current_lines += est
    if current:
        chunks.append(current)
    return chunks
