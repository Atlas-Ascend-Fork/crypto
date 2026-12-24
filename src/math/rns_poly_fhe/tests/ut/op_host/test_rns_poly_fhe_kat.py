# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent arbitrary-precision KAT and reduction-model verification for rns_poly_fhe."""

import json
import logging
from pathlib import Path
import unittest

LOGGER = logging.getLogger(__name__)
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
KAT_PATH = Path(__file__).resolve().parents[2] / "assets" / "rns_poly_fhe_kat_golden.json"


def compute_barrett_mu(q: int) -> int:
    """Compute exact floor(2^64 / q) using arbitrary-precision integer arithmetic."""
    return (1 << 64) // q


def compute_shoup(w: int, q: int) -> int:
    """Compute exact floor(w * 2^32 / q)."""
    return (w << 32) // q


def sim_shoup_mul(src: int, w: int, q: int) -> int:
    """Bit-exact model of RnsModOps::Shoup for any uint32 src and w < q < 2^31."""
    ws = compute_shoup(w, q)
    high = (src * ws) >> 32
    rem = (src * w - high * q) & MASK32
    return rem - q if rem >= q else rem


def sim_reduce_bounded(x: int, q: int, mu: int) -> int:
    """Bit-exact model of RnsWideOps::ReduceBounded."""
    shift = q.bit_length() - 2
    recip = (mu >> (32 - shift)) & MASK32
    lo = x & MASK32
    hi = (x >> 32) & MASK32
    z = (((lo >> shift) + ((hi << (32 - shift)) & MASK32)) & MASK32) if shift else lo
    quot = (z * recip) >> 32
    rem = (lo - (quot * q)) & MASK32
    return rem - q if rem >= q else rem


def sim_reduce_product30(x: int, q: int, mu: int) -> int:
    """Bit-exact model of RnsWideOps::ReduceProduct30."""
    shift = q.bit_length() - 1
    recip = (mu >> (32 - shift)) & MASK32
    lo = x & MASK32
    hi = (x >> 32) & MASK32
    z = ((lo >> shift) + ((hi << (32 - shift)) & MASK32)) & MASK32
    quot = (z * recip) >> 32
    rem = (lo - (quot * q)) & MASK32
    if rem >= q:
        rem -= q
    if rem >= q:
        rem -= q
    return rem


def sim_reduce_full64(x: int, q: int, mu: int) -> int:
    """Bit-exact model of RnsWideOps::Reduce for arbitrary uint64 x and q < 2^31."""
    q_hat = (x * mu) >> 64
    rem = ((x & MASK32) - ((q_hat & MASK32) * q)) & MASK32
    if rem >= q:
        rem -= q
    if rem >= q:
        rem -= q
    return rem


def sim_small_mac_reduce(pairs: list[tuple[int, int]], q: int, mu: int) -> int:
    """Bit-exact model of RnsSmallMac + RnsSumReducer (<= 8 terms, q <= 2^29)."""
    c0, c1, c2 = 0, 0, 0
    for idx, (a, b) in enumerate(pairs):
        al, ah = a & 0xFFFF, a >> 16
        bl, bh = b & 0xFFFF, b >> 16
        p00 = (al * bl) & MASK32
        cross = (((al * bh) & MASK32) + ((ah * bl) & MASK32) + (p00 >> 16)) & MASK32
        c0 = (c0 + (p00 & 0xFFFF)) & MASK32
        c1 = (c1 + cross) & MASK32
        c2 = (c2 + ((ah * bh) & MASK32)) & MASK32
        if (idx & 3) == 3 and idx + 1 < len(pairs):
            c1 = (c1 + (c0 >> 16)) & MASK32
            c0 &= 0xFFFF
            c2 = (c2 + (c1 >> 16)) & MASK32
            c1 &= 0xFFFF
    mid = (c1 + (c0 >> 16)) & MASK32
    lo = ((c0 & 0xFFFF) + ((mid & 0xFFFF) << 16)) & MASK32
    hi = (c2 + (mid >> 16)) & MASK32
    shift = q.bit_length() - 2
    recip = (mu >> (32 - shift)) & MASK32
    z = (((lo >> shift) + ((hi << (32 - shift)) & MASK32)) & MASK32) if shift else lo
    zh = (hi >> shift) if shift else hi
    quot = (((z * recip) >> 32) + ((zh * recip) & MASK32)) & MASK32
    rem = (lo - ((quot * q) & MASK32)) & MASK32
    return sim_shoup_mul(rem, 1, q)


class TestRnsPolyFheKat(unittest.TestCase):
    """Verify golden KAT vectors and bit-exact reduction models across prime boundaries."""

    def test_kat_golden_vectors(self) -> None:
        payload = json.loads(KAT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("schema_version"), 1)
        self._verify_constants(payload.get("constants", []))
        self._verify_binary_cases(payload.get("binary_cases", []))
        self._verify_ct_mul_cases(payload.get("ct_mul_cases", []))
        self._verify_mac_cases(payload.get("mac_cases", []))
        self._verify_ks_ip_cases(payload.get("ks_ip_cases", []))

    def test_reduction_models_all_boundaries(self) -> None:
        primes = [3, 65537, 268369921, 536870909, 536870923, 1073479681, 1431655757, 1431655769, 2147483647]
        for q in primes:
            mu = compute_barrett_mu(q)
            samples = [0, 1, 2 % q, q // 2, (q // 2 + 1) % q, max(0, q - 2), q - 1]
            self._check_single_product_reduction(q, mu, samples)
            self._check_small_mac_boundary(q, mu)

    def _verify_constants(self, entries: list[dict]) -> None:
        self.assertGreaterEqual(len(entries), 9)
        for entry in entries:
            q = entry["q"]
            self.assertEqual(compute_barrett_mu(q), entry["mu"])
            self.assertEqual(compute_shoup(entry["w"], q), entry["w_shoup"])

    def _verify_binary_cases(self, cases: list[dict]) -> None:
        self.assertGreaterEqual(len(cases), 4)
        for case in cases:
            q = case["q"]
            a_vals = case["a"]
            b_vals = case["b"]
            self.assertEqual([(x + y) % q for x, y in zip(a_vals, b_vals)], case["add"])
            self.assertEqual([(x - y) % q for x, y in zip(a_vals, b_vals)], case["sub"])
            self.assertEqual([(x * y) % q for x, y in zip(a_vals, b_vals)], case["mul"])
            w = case["scalar"]
            self.assertEqual([sim_shoup_mul(x, w, q) for x in a_vals], case["mul_scalar"])

    def _verify_ct_mul_cases(self, cases: list[dict]) -> None:
        self.assertGreaterEqual(len(cases), 2)
        for case in cases:
            q = case["q"]
            a0, a1 = case["a0"], case["a1"]
            b0, b1 = case["b0"], case["b1"]
            exp0 = [(u0 * v0) % q for u0, v0 in zip(a0, b0)]
            exp1 = [(u0 * v1 + u1 * v0) % q for u0, u1, v0, v1 in zip(a0, a1, b0, b1)]
            exp2 = [(u1 * v1) % q for u1, v1 in zip(a1, b1)]
            self.assertEqual(exp0, case["out0"])
            self.assertEqual(exp1, case["out1"])
            self.assertEqual(exp2, case["out2"])

    def _verify_mac_cases(self, cases: list[dict]) -> None:
        self.assertGreaterEqual(len(cases), 2)
        for case in cases:
            q = case["q"]
            mu = compute_barrett_mu(q)
            x_terms = case["x_terms"]
            p_terms = case["p_terms"]
            expected = sum(x * p for x, p in zip(x_terms, p_terms)) % q
            self.assertEqual(expected, case["out"])
            if len(x_terms) <= 8 and q <= 0x20000000:
                self.assertEqual(sim_small_mac_reduce(list(zip(x_terms, p_terms)), q, mu), expected)

    def _verify_ks_ip_cases(self, cases: list[dict]) -> None:
        self.assertGreaterEqual(len(cases), 2)
        for case in cases:
            q = case["q"]
            acc0 = sum(x * k for x, k in zip(case["digits_x"], case["key0"])) % q
            acc1 = sum(x * k for x, k in zip(case["digits_x"], case["key1"])) % q
            if case.get("has_affine"):
                acc0 = (acc0 + case["orig0"] * case["factor"]) % q
                acc1 = (acc1 + case["orig1"] * case["factor"]) % q
            self.assertEqual([acc0, acc1], case["out"])

    def _check_single_product_reduction(self, q: int, mu: int, samples: list[int]) -> None:
        for a in samples:
            for b in samples:
                prod = a * b
                expected = prod % q
                self.assertEqual(sim_reduce_full64(prod, q, mu), expected)
                if q <= 0x20000000:
                    self.assertEqual(sim_reduce_bounded(prod, q, mu), expected)
                elif q <= 0x55555555:
                    self.assertEqual(sim_reduce_product30(prod, q, mu), expected)
                self.assertEqual(sim_shoup_mul(a, b, q), expected)

    def _check_small_mac_boundary(self, q: int, mu: int) -> None:
        if q > 0x20000000:
            worst4 = 4 * (q - 1) * (q - 1)
            self.assertLessEqual(worst4, MASK64)
            self.assertEqual(sim_reduce_full64(worst4, q, mu), worst4 % q)
            return
        worst_pairs = [(q - 1, q - 1)] * 8
        expected = (8 * (q - 1) * (q - 1)) % q
        self.assertEqual(sim_small_mac_reduce(worst_pairs, q, mu), expected)
        self.assertEqual(sim_reduce_full64(8 * (q - 1) * (q - 1), q, mu), expected)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
