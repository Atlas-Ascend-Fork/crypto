#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Pure-stdlib Host UTs for NTT/INTT KAT golden vectors and Vector SSA codegen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

COMPONENT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = COMPONENT_ROOT / "scripts" / "fhe_codegen"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from codegen.middle import generate as generate_middle  # noqa: E402
from codegen.ntt import reconstruction_finish  # noqa: E402
from codegen.ntt_tiles import generate as generate_ntt_tiles  # noqa: E402
from codegen.vector import schedule as schedule_ssa  # noqa: E402

MASK32 = 0xFFFFFFFF


def bitrev(x: int, bits: int) -> int:
    y = 0
    for _ in range(bits):
        y = (y << 1) | (x & 1)
        x >>= 1
    return y


def _build_root_table(n: int, q: int, base: int) -> list[int]:
    logn = n.bit_length() - 1
    table = [0] * n
    power = 1
    for k in range(n):
        table[bitrev(k, logn)] = power
        power = (power * base) % q
    return table


def _fwd_stage(out: list[int], table: list[int], q: int, h: int) -> None:
    m = len(out) // (2 * h)
    for g in range(m):
        w = table[m + g]
        off = g * 2 * h
        for j in range(h):
            a = out[off + j]
            t = (out[off + j + h] * w) % q
            out[off + j] = (a + t) % q
            out[off + j + h] = (a - t) % q


def _inv_stage(out: list[int], table: list[int], q: int, h: int) -> None:
    m = len(out) // (2 * h)
    for g in range(m):
        w = table[m + g]
        off = g * 2 * h
        for j in range(h):
            a = out[off + j]
            b = out[off + j + h]
            out[off + j] = (a + b) % q
            out[off + j + h] = ((a - b) * w) % q


def reference_ntt(poly: list[int], q: int, psi: int, *, inverse: bool = False) -> list[int]:
    n = len(poly)
    base = pow(psi, -1, q) if inverse else psi
    table = _build_root_table(n, q, base)
    out = [v % q for v in poly]
    if not inverse:
        h = n // 2
        while h >= 1:
            _fwd_stage(out, table, q, h)
            h //= 2
        return out
    h = 1
    while h < n:
        _inv_stage(out, table, q, h)
        h *= 2
    inv_n = pow(n, -1, q)
    return [(v * inv_n) % q for v in out]


def sha256_u32(vals: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(vals)}I", *vals)).hexdigest()


def _eval_vec_binop(opcode: str, lhs: list[int], rhs: list[int]) -> list[int]:
    if opcode == "add":
        return [(x + y) & MASK32 for x, y in zip(lhs, rhs)]
    if opcode == "sub":
        return [(x - y) & MASK32 for x, y in zip(lhs, rhs)]
    return [(x * y) & MASK32 for x, y in zip(lhs, rhs)]


def _eval_scalar_op(opcode: str, lhs: list[int], val: int) -> list[int]:
    if opcode in ("muls", "mul_scalar"):
        return [(x * val) & MASK32 for x in lhs]
    if opcode == "add_scalar":
        return [(x + val) & MASK32 for x in lhs]
    if opcode in ("shl", "shl_scalar"):
        return [(x << val) & MASK32 for x in lhs]
    return [(x >> val) & MASK32 for x in lhs]


def _eval_ssa_op(op, read, scalars: dict[str, int]) -> list[int]:
    if op.opcode == "gather":
        src, off = read(op.inputs[0]), read(op.inputs[1])
        return [src[((o + op.immediate) & MASK32) // 4] for o in off]
    if op.opcode in ("add", "sub", "mul"):
        return _eval_vec_binop(op.opcode, read(op.inputs[0]), read(op.inputs[1]))
    if op.opcode in ("muls", "shl", "shr"):
        return _eval_scalar_op(op.opcode, read(op.inputs[0]), op.immediate)
    if op.opcode in ("mul_scalar", "add_scalar", "shl_scalar", "shr_scalar"):
        return _eval_scalar_op(op.opcode, read(op.inputs[0]), scalars.get(op.inputs[1], 0))
    raise NotImplementedError(op.opcode)


def run_ssa_physical(plan, inputs: dict[str, list[int] | int]) -> tuple[list[int], ...]:
    """Execute a scheduled uint32 vector SSA graph on physical UB slots (pure Python)."""
    plan.validate()
    first_vec = next(inputs[k] for k in plan.program.inputs)
    length = len(first_vec)
    ext = {k: [v & MASK32 for v in inputs[k]] for k in plan.program.inputs}
    scalars = {k: int(inputs[k]) & MASK32 for k in plan.program.scalar_inputs}
    slots = [[0] * length for _ in range(plan.vectors)]

    def read(name: str) -> list[int]:
        return ext[name] if name in ext else slots[plan.slots[name]]

    for stage in plan.stages:
        updates = {plan.slots[op.result]: _eval_ssa_op(op, read, scalars) for op in stage}
        for slot_idx, val in updates.items():
            slots[slot_idx] = val
    return tuple(slots[plan.slots[name]] for name in plan.program.outputs)


def balanced_digits(val: int, q: int) -> list[int]:
    cur = val - q if val > q // 2 else val
    digits = []
    for _ in range(4):
        d = (cur + 128) % 256 - 128
        digits.append(d)
        cur = (cur - d) // 256
    if cur != 0:
        raise ValueError(f"balanced_digits residual {cur} for val={val}, q={q}")
    return digits


def _pack_rhs_column_digits(w: list[list[int]], col: int, bo: int, q: int) -> list[int]:
    digits = []
    for k_row in w:
        weight = k_row[col]
        for byte_in in range(4):
            shifted = (weight * (256 ** byte_in)) % q
            digits.append(balanced_digits(shifted, q)[bo])
    return digits


def _append_cube_cell(
    a_row: list[int],
    b_col: list[list[int]],
    cube_flat: list[int],
    cube_planes: list[list[int]],
) -> None:
    for bo in range(4):
        acc = sum(x * y for x, y in zip(a_row, b_col[bo]))
        if abs(acc) > (1 << 24):
            raise ValueError(f"Cube partial sum overflow: {acc}")
        cube_flat.append(acc & MASK32)
        cube_planes[bo].append(acc & MASK32)


def _simulate_balanced_cube(a: list[list[int]], w: list[list[int]], q: int) -> tuple[list[int], list[list[int]]]:
    rows, cols = len(a), len(w[0])
    a_dig = [[d for val in row for d in balanced_digits(val, q)] for row in a]
    b_dig = [[_pack_rhs_column_digits(w, c, bo, q) for bo in range(4)] for c in range(cols)]
    cube_flat: list[int] = []
    cube_planes: list[list[int]] = [[] for _ in range(4)]
    for r in range(rows):
        for c in range(cols):
            _append_cube_cell(a_dig[r], b_dig[c], cube_flat, cube_planes)
    return cube_flat, cube_planes


def _attach_ssa_kind_inputs(
    kind: str,
    q: int,
    count: int,
    lazy: bool,
    inputs: dict[str, list[int] | int],
    exp: list[int],
    rng: random.Random,
) -> list[int]:
    if kind == "middle":
        tw = [rng.randrange(q) for _ in range(count)]
        inputs["weights"] = tw
        inputs["shoups"] = [(v << 32) // q for v in tw]
        return [(e * t) % q for e, t in zip(exp, tw)]
    if kind == "rescale":
        orig = [rng.randrange(q) for _ in range(count)]
        weight = q - 2
        shoup = (weight << 32) // q
        inputs.update(
            original=orig,
            bias=q * (2 if lazy else 1),
            weight=weight,
            shoupLow=shoup & 0xFFFF,
            shoupHigh=shoup >> 16,
        )
        return [((o - e) * weight) % q for o, e in zip(orig, exp)]
    return exp


def _build_ssa_case_inputs(
    kind: str,
    q: int,
    count: int,
    expected: list[int],
    cube_flat: list[int],
    cube_planes: list[list[int]],
    byte_major: bool,
    rng: random.Random,
) -> tuple[dict[str, list[int] | int], list[int], bool]:
    shift = q.bit_length() - 2
    reciprocal = (1 << (32 + shift)) // q
    inputs: dict[str, list[int] | int] = {
        "cube": cube_flat,
        "columns": [0xDEADBEEF] * count,
        "correction": [0x12345678] * count,
        "offsets": [i * 16 for i in range(count)],
        "colOffsets": [0] * count,
        "shift": shift,
        "inverseShift": 32 - shift,
        "reciprocalLow": reciprocal & 0xFFFF,
        "reciprocalHigh": reciprocal >> 16,
        "prime": q,
        "negativePrime": (-q) & MASK32,
        "byteBias": 1 << 24,
        "primeBiasHigh": (q - 65793) & MASK32,
    }
    lazy = q <= 0x55555555
    exp = _attach_ssa_kind_inputs(kind, q, count, lazy, inputs, list(expected), rng)
    if byte_major:
        for bo in range(4):
            inputs[f"cube{bo}"] = cube_planes[bo]
    return inputs, exp, lazy


def _compile_and_query_layout(compiler: str, tmp_path: Path, signed: bool, rows: int) -> tuple[list[int], dict]:
    out = generate_ntt_tiles(signed=signed, byte_major=signed, rows=rows)
    meta = json.loads(out["ntt_schedule.json"])
    middle = generate_middle(hoist=not signed)["middle_schedule.h"]
    pattern = r"constexpr uint32_t (?:ntt_work_vectors|middle_work_vectors|middle_invariant_vectors) = \d+;"
    decls = "\n".join(re.findall(pattern, out["ntt_schedule.h"] + "\n" + middle))
    (tmp_path / "ntt_representation_config.h").write_text(out["ntt_representation_config.h"], encoding="utf-8")
    src = (
        "#include <cstdint>\n#include <iostream>\n"
        '#include "ntt_representation_config.h"\n'
        f"#define TURBOFHE_NPU_NTT_ROWS {rows}\n"
        f"namespace turbofhe_npu {{ {decls} }}\n"
        '#include "ntt_layout.h"\n'
        "int main() {\n"
        "    using namespace turbofhe_npu;\n"
        "    constexpr uint32_t bytes = ntt_tile_rows * 256U * 4U;\n"
        "    std::cout << ntt_scratch_vectors << ' ' << ntt_metadata_vectors << ' '\n"
        "              << (ntt_total_scratch_vectors + ntt_input_slots * ntt_plain_input_vectors + 1) * bytes\n"
        "              << ' '\n"
        "              << (ntt_total_scratch_vectors + ntt_input_slots * ntt_middle_input_vectors + 1) * bytes\n"
        "              << ' '\n"
        "              << (ntt_total_scratch_vectors + ntt_input_slots * ntt_rescale_input_vectors + 1) * bytes\n"
        "              << ' '\n"
        "              << (ntt_total_scratch_vectors + 1 + ntt_input_slots * ntt_middle_input_vectors + 1) * bytes\n"
        "                   + (ntt_tile_rows / 4U) * 256U * 4U << '\\n';\n"
        "}\n"
    )
    cpp, exe = tmp_path / "check.cpp", tmp_path / "check"
    cpp.write_text(src, encoding="utf-8")
    res = subprocess.run(
        [compiler, "-std=c++17", "-I" + str(COMPONENT_ROOT / "op_kernel" / "fhe"), str(cpp), "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    vals = list(map(int, subprocess.check_output([str(exe)], text=True).split()))
    return vals, meta


class TestNttFheCodegenAndKat(unittest.TestCase):
    def test_kat_golden_vectors_match_reference(self) -> None:
        kat_path = COMPONENT_ROOT / "tests" / "assets" / "ntt_fhe_kat_golden.json"
        data = json.loads(kat_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], 1)
        self.assertGreaterEqual(len(data["cases"]), 6)

        for entry in data["cases"]:
            n, q, psi, idx = entry["n"], entry["q"], entry["psi"], entry["seed_index"]
            if n > 1024:
                self.assertEqual(pow(psi, n, q), q - 1)
                self.assertEqual((q - 1) % (2 * n), 0)
                continue
            poly = [(i * 2654435761 + idx * 97 + 13) % q for i in range(n)]
            poly[0], poly[1], poly[2], poly[3], poly[4], poly[5] = 0, 1, q // 2, q // 2 + 1, q - 2, q - 1
            self.assertEqual(sha256_u32(poly), entry["input_sha256"])
            fwd = reference_ntt(poly, q, psi, inverse=False)
            self.assertEqual(sha256_u32(fwd), entry["ntt_sha256"])
            self.assertEqual(fwd[:8], entry["ntt_head8"])
            self.assertEqual(fwd[-4:], entry["ntt_tail4"])
            if "ntt" in entry:
                self.assertEqual(fwd, entry["ntt"])
            self.assertEqual(reference_ntt(fwd, q, psi, inverse=True), poly)

    def test_signed_cube_ssa_epilogue_exact(self) -> None:
        rng = random.Random(3816)
        for q in (65537, 31326209, 1092616193, 2147352577):
            self._verify_prime_ssa_modes(q, rng)

    def test_generated_headers_match_codegen_and_ub_budget(self) -> None:
        gen_dir = COMPONENT_ROOT / "op_kernel" / "fhe" / "generated"
        info = json.loads((gen_dir / "ntt_schedule.json").read_text(encoding="utf-8"))
        self.assertEqual(info["tile_rows"], 8)
        self.assertTrue(info["signed_digits"])
        self.assertTrue(info["byte_major"])
        self.assertEqual(info["ub_upper_bound"], 170 * 1024)
        self.assertLessEqual(info["ub_upper_bound"], 192 * 1024)

        compiler = shutil.which("c++")
        if compiler is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for signed in (False, True):
                for rows in (4, 8):
                    vals, meta = _compile_and_query_layout(compiler, tmp_path, signed, rows)
                    self.assertLessEqual(meta["ub_upper_bound"], 192 * 1024)
                    expected_vals = [
                        meta["scratch_vectors"],
                        meta["metadata_vectors"],
                        meta["ub_allocations"]["plain"],
                        meta["ub_allocations"]["middle"],
                        meta["ub_allocations"]["rescale"],
                        meta["ub_allocations"]["middle_pack"],
                    ]
                    self.assertEqual(vals, expected_vals)

    def _verify_prime_ssa_modes(self, q: int, rng: random.Random) -> None:
        rows, dim, cols = 2, 32, 4
        a = [[rng.randrange(q) for _ in range(dim)] for _ in range(rows)]
        a[0][:6] = [0, 1, q // 2, q // 2 + 1, q - 2, q - 1]
        a[1][0] = q - 1
        w = [[rng.randrange(q) for _ in range(cols)] for _ in range(dim)]
        expected = [sum(a[r][k] * w[k][c] for k in range(dim)) % q for r in range(rows) for c in range(cols)]
        cube_flat, cube_planes = _simulate_balanced_cube(a, w, q)
        for byte_major in (False, True):
            for kind in ("plain", "middle", "rescale"):
                inputs, exp, lazy = _build_ssa_case_inputs(
                    kind, q, rows * cols, expected, cube_flat, cube_planes, byte_major, rng
                )
                recipe = reconstruction_finish(kind, signed=True, lazy=lazy, byte_major=byte_major)
                for mode in ("dependency", "serial"):
                    (actual,) = run_ssa_physical(schedule_ssa(recipe, mode=mode), inputs)
                    self.assertEqual(actual, exp)


if __name__ == "__main__":
    unittest.main()
