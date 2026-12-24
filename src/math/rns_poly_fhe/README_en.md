# 31-bit RNS Polynomial Arithmetic Primitives (`rns_poly_fhe`)

[简体中文](README.md) | English

## Overview

`rns_poly_fhe` provides protocol-agnostic Ascend C 31-bit Residue Number System (RNS) polynomial arithmetic primitives for Fully Homomorphic Encryption (BGV / BFV / CKKS) over canonical unsigned `uint32_t` ordinary residues in `[0, q_l)` with odd moduli `3 <= q_l < 2^31` and Barrett reciprocals `mu_l = floor(2^64 / q_l)`.

It resides in `src/math/` with no dependency on upper-layer FHE scheme state, relinearization key management, or rescaling protocols, allowing independent compilation, testing, and reuse across FHE schemes.

## Implemented Operators and Parameter Coverage

| Category | C API | Mathematical Contract (per modulus `q_l`) | Accelerated Path |
| --- | --- | --- | --- |
| Elementwise mod add / sub / mul | `ascend_rns_poly_binary_u32` / `add` / `sub` / `mul` | `(a +- b) mod q_l`, `(a * b) mod q_l` with `a_batch` / `b_batch` / `b_n` broadcast | 1024/256-lane AIV vector kernels (tiered Barrett: `ReduceBounded` / `ReduceProduct30` / 64-bit `Reduce`) + scalar fallback |
| Scalar constant multiply | `ascend_rns_poly_mul_scalar_u32` | `(a * c_l) mod q_l` | Vector Shoup constant multiply without 64-bit carry chain |
| Degree-1 ciphertext add / sub | `ascend_rns_ct_add_u32` / `ascend_rns_ct_sub_u32` | `(a0 +- b0, a1 +- b1) mod q_l` | 1024/256-lane AIV vector kernels |
| Degree-1 ciphertext tensor product / square (no relin) | `ascend_rns_ct_mul_no_relin_u32` | `(a0*b0, a0*b1 + a1*b0, a1*b1) mod q_l`; auto-dispatches to fused squaring when `a0 == b0 && a1 == b1` | Single-pass fused UB kernel: reads inputs once, accumulates cross term in 64-bit before one reduction; squaring halves reads and drops 1 wide product |
| RNS ciphertext-plaintext weighted MAC | `ascend_rns_poly_mac_u32` | `out[c,l,i] = sum_t (x[t,c,l,i] * p[t,l,i]) mod q_l` | Radix-`2^16` deferred-carry `RnsSmallMac` for `terms <= 8 && q <= 2^29`; overflow-free chunked 64-bit MAC otherwise |
| KeySwitch dual-key inner product (optional affine epilogue) | `ascend_rns_keyswitch_inner_product_u32` | `sum_d (x[b,d,l,i] * k_c[d,kl(l),i]) + [l < cur] * orig_c[b,l,i] * f_l mod q_l` | Reads `x` once for both `k0`/`k1` accumulators with optional fused Shoup affine epilogue |

- **Moduli**: `1 <= limbs <= 128`, pairwise coprime odd integers `3 <= q_l < 2^31`.
- **Polynomial degree `N`**: Supports any `N >= 1`; routes to 1024-lane vector kernels when `N % 1024 == 0`, 256-lane vector kernels when `N % 256 == 0`, and 64-byte cache-line-aligned scalar fallback otherwise.
- **Supported SoCs**: Ascend 910B (`ascend910b`), Ascend 910_93 (`ascend910_93`), Ascend 950 (`ascend950`).
- **CANN compatibility**: Supports both CANN 9.0+ native `ASC` compilation and CANN 8.3 `ascendc.cmake`.

## Directory Layout

```text
src/math/rns_poly_fhe/
├── CMakeLists.txt
├── LICENSE
├── README.md / README_en.md
├── cmake/npu_lib.cmake
├── op_host/
│   ├── rns_poly_fhe_ops.h          # Public C ABI
│   ├── rns_poly_fhe_internal.h     # Validation, Barrett/Shoup helpers, dispatch plans
│   ├── rns_poly_fhe_platform.h     # AIV core count query
│   ├── rns_poly_fhe_tiling.cpp
│   └── rns_poly_fhe_runtime.cpp    # Host simulation and Ascend device runtime
├── op_kernel/                      # 9 single-entry AIV kernels + vector modular headers + ASC launch TU
├── examples/main.cpp               # Standalone usage example
└── tests/                          # Host UT, Python KAT, and Ascend Device ST
```

## Build and Test

### Host Unit Tests (Zero CANN Dependency)

```bash
bash build.sh -u --ophost --components=math/rns_poly_fhe
```

### Ascend Device Build and System Tests

CANN 9.0+ (native `ASC` language auto-detected):

```bash
source /path/to/cann-9.0.0/set_env.sh
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --pkg --components=math/rns_poly_fhe
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --st --components=math/rns_poly_fhe
```

CANN 8.3.x (verified on Ascend 910B3 + CANN 8.3.RC1):

```bash
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S src/math/rns_poly_fhe -B build/rns_poly_fhe-st \
  -DCMAKE_BUILD_TYPE=Release \
  -DCANN_BUILD_DEVICE=ON \
  -DCANN_BUILD_TESTS=ON \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build/rns_poly_fhe-st -j8
ctest --test-dir build/rns_poly_fhe-st --output-on-failure -V
```

## Ascend 910B3 Benchmark Results

Environment: Ascend 910B3 (CANN 8.3.RC1), device-resident buffers (excluding H2D/D2H transfers), mean over 15 iterations after 3 warmups. Shape: `N = 65536`, `limbs = 16` (28-bit NTT primes), `batch = 4` (16 MiB per polynomial component):

| Operator / Path | Device-Resident Latency | Notes |
| --- | ---: | --- |
| `ascend_rns_poly_add_u32` | 0.104 ms | 48 MiB effective traffic (~484 GB/s) |
| `ascend_rns_poly_mul_scalar_u32` | 0.145 ms | Vector Shoup multiply, 2.23x faster than general `poly_mul` |
| `ascend_rns_poly_mul_u32` | 0.323 ms | 1024-lane `ReduceBounded` Barrett multiply |
| Unfused degree-1 ciphertext tensor product (5 `binary` calls) | 1.393 ms | 4 `poly_mul` + 1 `poly_add` baseline |
| `ascend_rns_ct_mul_no_relin_u32` (fused single-pass) | 0.479 ms | **2.91x** speedup over unfused 5-kernel sequence |
| `ascend_rns_ct_mul_no_relin_u32` (fused square `a == b`) | 0.412 ms | **3.38x** speedup over unfused baseline |
| `ascend_rns_poly_mac_u32` (`terms = 8`, 2 components) | 0.341 ms | `RnsSmallMac` radix-`2^16` deferred-carry path |
| `ascend_rns_keyswitch_inner_product_u32` (`digits = 4`, `batch = 4`) | 0.726 ms | Single-pass `x` read accumulating both `k0` and `k1` |

Correctness: all 9 kernels (1024/256-lane vector paths and `CANN_RNS_POLY_FHE_OPTIMIZED=0` scalar fallback) passed bit-exact differential verification on Ascend 910B3 across 9 boundary moduli (`3`, `65537`, `268369921`, `536870909`, `536870923`, `1073479681`, `1431655757`, `1431655769`, `2147483647`) and extreme residues (`0, 1, q/2, q-2, q-1`).
