# Tests

English | [简体中文](README.md)

UT/ST describe test scope; Host/Kernel describe the code layer under test.

| Location | Coverage | Environment |
| --- | --- | --- |
| [`tests/ut/common/`](ut/common/) | Build options, component and test selection, and NTT performance baseline inputs | Python and pytest on the host |
| Component `tests/ut/op_host/` | Validation, tiling, scheduling, runtime mocks | C/C++, Python; no device |
| Component `tests/ut/op_kernel/` | CPU kernel tests for Keccak, SHAKE, and NTT | CANN tikicpulib and ABI-compatible GTest; no device |
| Component `tests/st/` | Public API through real kernels, compared with golden results | CANN and Ascend hardware |
| Component `tests/assets/` | Independent reference implementations, fixed vectors and data | Used by tests |

Run these commands from the repository root.

```bash
python3 -m pytest -q tests/ut/common
bash build.sh -u --ophost       # Host UT
bash build.sh -u --opkernel     # CPU Kernel UT
bash build.sh --st             # Device ST
bash build.sh -u               # All unit-test layers, excluding ST
```

The repository runner invokes CTest from each build directory. Host CTest and the
cross-component [device model](device_model/) project also run C++ models from
the SM2 and ec256 components under `tests/ut/op_kernel/`.

For CTest components, Host runs exclude the `device` and `kernel_ut` labels.
CPU Kernel UT enables `CANN_BUILD_CPU_DEBUG_TESTS=ON` and selects `kernel_ut`;
device ST selects `device`. NTT retains its component script for device validation.
Missing CANN dependencies for an explicitly requested test return failure.
CTest defaults to 1800 seconds per test. Override this with `--ut_timeout=<seconds>`. Pytest uses this timeout when `pytest-timeout` is installed.

`--allow_empty` only permits a request with no executable test entry points discovered; zero tests after CTest selection, build failures, and test failures still return failure.

The [PR pipeline](../.gitcode/workflows/crypto-actions.yml) enables Host UT. Run CPU Kernel UT and device ST separately. The [smoke script](../.gitcode/scripts/smoke.sh) runs device ST. Run framework tests using the [adapter instructions](../torch_extension/README_en.md).

Scripts to fetch NIST ACVP, Wycheproof, and GM/T vectors remain planned; see
[Scripts](../scripts/README_en.md). For shipped reference implementations and known
answers, see the [Keccak](../src/primitives/keccak/tests/README_en.md) and
[SHAKE](../src/algorithms/hash/shake/tests/README_en.md) test documentation.

The `op_api` layer is reserved for public ACLNN interface tests. It currently has no dedicated cases, so running `bash build.sh -u --opapi` alone reports an empty selection and exits with an error.
