# BitPlaneTransform (ACLNN)

English | [简体中文](README.md)

`BitPlaneTransform` performs bidirectional lossless conversion between row-major byte matrices and 32-lane bit-plane representations for bitsliced symmetric ciphers and Boolean circuits on `ascend910b` and `ascend910_93`.

## Operator Specification

- Input `x`: `uint8`, `FORMAT_ND`
  - `direction="transpose"`: shape `[N, C]`, `1 <= N <= 2^20`, `C in {1, 4, 8, 16, 32}`
  - `direction="inverse"`: shape `[G, 8 * C, 4]`, `G = ceil(n / 32)`, `1 <= n <= 2^20`
- Output `y`: `uint8`, `FORMAT_ND`
  - `direction="transpose"`: shape `[G, 8 * C, 4]`, grouping 32 rows per block with zero padding on incomplete tail groups; bit plane `q = 8 * c + b` is packed into 4 little-endian bytes
  - `direction="inverse"`: shape `[n, C]`, ignoring unused tail lanes in the final group
- Optional attributes: `direction` (default `"transpose"`), `n` (default `-1`, required row count for `"inverse"`)

## Layout

| Directory | Responsibility |
| --- | --- |
| `op_host/` | ACLNN operator definition, shape inference, and alignment-aware multi-core tiling |
| `op_kernel/` | 13 specialized AIV tiling keys, Stockham bit-transpose vector engines, and shared scalar helpers |
| `tests/` | Independent C++17 bit-exact reference, Host unit tests, and device ACLNN differential tests |

## Build and Test

Run Host unit tests from the repository root (requires only a C++17 compiler and CMake 3.16+):

```bash
bash build.sh -u --ophost --components=math/bit_plane_transform_aclnn
```

Build the custom operator package and run device differential tests on Ascend:

```bash
source /path/to/cann/set_env.sh
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --pkg --components=math/bit_plane_transform_aclnn
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --st --components=math/bit_plane_transform_aclnn
```

This component implements general bit-plane layout conversion and does not guarantee constant-time execution for secret inputs.
