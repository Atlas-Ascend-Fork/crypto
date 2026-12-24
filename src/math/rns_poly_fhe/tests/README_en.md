# `rns_poly_fhe` Test Guide

[简体中文](README.md) | English

## Test Layers

1. **Host Unit Tests (`ut/op_host`)**
   - `rns_poly_fhe_host` ([test_rns_poly_fhe_host.cpp](ut/op_host/test_rns_poly_fhe_host.cpp)): Validates modulus constraints, Barrett/Shoup constants, execution-path routing, broadcast semantics, ciphertext tensor product and squaring, RNS MAC, KeySwitch dual-key inner product (with and without affine epilogue), and negative error paths.
   - `rns_poly_fhe_kat_py` ([test_rns_poly_fhe_kat.py](ut/op_host/test_rns_poly_fhe_kat.py)): Independently verifies [rns_poly_fhe_kat_golden.json](assets/rns_poly_fhe_kat_golden.json) using Python arbitrary-precision integers and validates bit-exact models of `ReduceBounded`, `ReduceProduct30`, `Reduce`, `Shoup`, `RnsSmallMac`, and `RnsSumReducer` across 9 boundary moduli (`3` through `2^31 - 1`).
2. **Device System Tests (`st`)**
   - `rns_poly_fhe_device_vector` / `rns_poly_fhe_device_scalar` ([test_rns_poly_fhe_device.cpp](st/test_rns_poly_fhe_device.cpp)): Differentially verifies all 9 Ascend C kernels (1024/256-lane vector paths and scalar fallback) on real Ascend NPU hardware across all boundary moduli, broadcast modes, ciphertext tensor product/squaring, SmallMac and chunked 64-bit MAC/KeySwitch inner product, and prints device-resident latency benchmarks.

## Running Tests

```bash
# Host unit tests only (no Ascend device required)
bash build.sh -u --ophost --components=math/rns_poly_fhe

# Device system tests on Ascend NPU (vector and scalar paths)
bash build.sh --st --components=math/rns_poly_fhe
```
