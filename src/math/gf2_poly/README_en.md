# Gf2Poly

English | [简体中文](README.md)

The `Gf2Poly` component provides native Ascend C batched carry-less multiplication and monic polynomial modular reduction over the binary polynomial ring `GF(2)[x]`, serving cryptographic primitives and services such as AES-GCM (GHASH), XTS-AES, CRC-64, binary-field elliptic curves, and code-based post-quantum cryptography.

It uses direct Ascend C kernel launch without introducing ACLNN registry packaging or PyTorch dependencies.

## Status and Supported Parameters

- **Implementation status**: Supports native AIV Vector kernel execution on Ascend 910B (`ascend910b`) and Atlas A3 (`ascend910_93`), accompanied by an independent Host reference implementation.
- **Polynomial degree `mBits`**: `8`, `32`, `64`, `128`, and `256` (byte width `w = m / 8` in `{1, 4, 8, 16, 32}`, encoded in little-endian byte order).
- **Operation mode `Gf2PolyMode`**:
  - `Mul` (`0`): Batched carry-less multiplication `Z_i(x) = A_i(x) * B_i(x)`, mapping `(n, w)` inputs to `(n, 2w)` outputs.
  - `MulReduce` (`1`): Fused carry-less multiplication and modular reduction `Y_i(x) = (A_i(x) * B_i(x)) mod P(x)`, mapping `(n, w)` inputs to `(n, w)` outputs.
  - `Reduce` (`2`): Batched double-width polynomial modular reduction `Y_i(x) = T_i(x) mod P(x)`, mapping `(n, 2w)` inputs to `(n, w)` outputs.
- **Batch size `n`**: `1 <= n <= 1048576` (`2^20`), supporting arbitrary prime batch sizes and unaligned device memory offsets.
- **Modulus polynomial `modPoly`**: Little-endian monic degree-`m` polynomial of `w + 1` bytes (`modPoly[w] == 1`), supporting arbitrary sparse (trinomial/pentanomial) and dense monic polynomials.

## Directory Layout

| Directory | Purpose |
| --- | --- |
| `op_host/` | Parameter and buffer range validation, 24-route specialized tiling, direct runtime launch, and CPU reference oracle |
| `op_kernel/` | Kernel template dispatcher, width-specialized carry-less multiplication and reduction headers, and shared tiling struct |
| `tests/ut/op_host/` | Device-free Host validation, KAT vectors, and 24-route tiling unit tests |
| `tests/st/` | End-to-end Ascend device differential system tests (covering all widths, modes, dense moduli, unaligned GM slices, and guard canaries) |
| `examples/` | Self-contained native device memory and ACL stream launch example |
| `cmake/` | Device direct-launch shared library build and header installation rules |

## Build and Verification

Run all commands below from the repository root. Host builds and Host unit tests require only a C++17 compiler and CMake 3.16+:

```bash
bash build.sh -u --ophost --components=math/gf2_poly
```

After sourcing the CANN environment, build the device library and run on-device system tests (ST):

```bash
source /path/to/cann/set_env.sh
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --pkg --components=math/gf2_poly
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --st --components=math/gf2_poly
```

Verified on real Ascend 910B4 hardware across 140 end-to-end NPU differential test cases covering all 24 tiling routes, AES/GHASH standard vectors, dense random monic moduli, unaligned Global Memory offsets, and pre/post buffer guard canaries.

## Internal Interface Contract

`Gf2PolyParams`, `Gf2PolyBuffers`, `PrepareGf2PolyLaunch`, `LaunchGf2Poly`, and `ComputeGf2PolyReference` in [op_host/gf2_poly_internal.h](op_host/gf2_poly_internal.h) form an internal C++17 math-engine interface rather than a frozen public C ABI under top-level `include/cann_crypto/`. Callers own all device Global Memory (GM) buffers and the `aclrtStream`; `LaunchGf2Poly` enqueues the kernel asynchronously without synchronizing the stream, and the writable output buffer `y` must be disjoint from required read-only input buffers. Device builds install the internal header under `<prefix>/include/cann_crypto/gf2_poly/gf2_poly_internal.h`.

This component is designed as a high-throughput algebraic engine: modular reduction dispatches on public `modPoly` structure and uses UB lookup tables (`vgatherb`) on general dense moduli, and has not been certified as machine-level constant-time or side-channel resistant for secret operands.
