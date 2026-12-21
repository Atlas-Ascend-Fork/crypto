# Gf2kMulSquare (ACLNN)

English | [简体中文](README.md)

Batch binary extension field $\mathrm{GF}(2^k)$ multiplication and squaring ACLNN custom operator component for Ascend AI Core (AIV-only, zero workspace).

## Operator Specification

- **Operator Name**: `Gf2kMulSquare`
- **Inputs**:
  - `a`: `uint8`, `ND` format, shape `[N, k / 8]`, little-endian byte and bit order
  - `b`: `uint8`, `ND` format, shape `[N, k / 8]` (ignored when `operation="square"`)
- **Output**:
  - `c`: `uint8`, `ND` format, shape `[N, k / 8]`
- **Attributes**:
  - `k`: `int64`, required, supports `8` ($\mathrm{GF}(2^8)$) and `128` ($\mathrm{GF}(2^{128})$)
  - `operation`: `string`, optional, defaults to `"mul"`, supports `"mul"` and `"square"`
- **Irreducible Polynomials**:
  - $k = 8$: $x^8 + x^4 + x^3 + x + 1$ (`0x11B`)
  - $k = 128$: $x^{128} + x^7 + x^2 + x + 1$
- **Supported Targets**: `ascend910b`, `ascend910_93`

## Build and Test

Run Host unit tests from the repository root (no Ascend device required):

```bash
bash build.sh -u --ophost --components=math/gf2k_mul_square_aclnn
```

Build the custom operator package and run device differential tests in a CANN SDK environment with an Ascend device:

```bash
bash build.sh --components=math/gf2k_mul_square_aclnn --st
```

## Security Notice

This component implements general finite-field arithmetic and does not provide constant-time guarantees for secret inputs.
