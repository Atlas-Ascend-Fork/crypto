# uint256 Ascend C correctness tests

This standalone project targets **dav-2201 / Ascend 910B** with CANN 9.0.
It is not added to the default host-only build and requires a real NPU.
The internal device functions are in `../../op_kernel/uint256_device_internal.h`.

The implementation is a scalar correctness baseline with eight little-endian
32-bit limbs. `Add` and `Subtract` return the low 256 bits and a carry/borrow.
Output can alias either input. This minimal executable tests raw add/subtract
only. The shared header also contains modular operations used by the full
SM2 baseline; see [the complete NPU tests](../../../../algorithms/signature/sm2/tests/npu/README.md).

The executable first checks a complete host/device memory round trip: eight
blocks write distinct 32-byte regions; all 64 returned words must match.
It then compares both arithmetic operations with the existing CPU reference:

- 4,142 input pairs: 46 boundary cases and 4,096 fixed-seed random pairs.
- Batch sizes 1, 7, 8, 9, 17 and 4,142; block counts 1 and 8.
- Separate outputs, output aliasing the left input, and output aliasing the right
  input, exercised in device-local arrays.
- Full carry and borrow chains, overflow, underflow, zero, all-one inputs.
- Every output limb, carry, borrow, and DMA padding word is checked.
- ACL setup, allocation, copies, synchronization, and cleanup failures fail
  the executable. Outputs are initialized with sentinels before each launch.

There are 36 arithmetic launches and 25,104 record comparisons per test run.
Each comparison checks an addition and a subtraction. This is not 25,104
distinct input pairs. Seed: `0x534d3206`.

## Build and run

Initialize the CANN environment provided by the installation, then from the
repository root:

```bash
cmake -S src/math/uint256/tests/device -B build/uint256-device \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_ASC_RUN_MODE=npu
cmake --build build/uint256-device --parallel 4
cmake -E chdir build/uint256-device ctest --verbose --no-tests=error
```

`ASCEND_TOOLKIT_HOME` must point to the CANN toolkit. The test uses logical
device 0; the container's physical NPU number can differ. The kernel target is
explicitly `dav-2201`. Other architectures and simulation modes have not been
validated. Mixed ASC/C++ sources explicitly use the ASC linker so runtime
dependencies are supplied by Bisheng.

The device test uses AIV-only kernels and DMA transfers in 32-byte units.
These choices satisfy the device execution and alignment requirements; no
performance claim is made. The project does not measure speed or provide a
stable public launch API.

2026-10-19: the memory round trip and all 36 arithmetic configurations passed
on a CANNLab Ascend 910B3 NPU with CANN 9.0.0, Bisheng clang 15.0.5,
GNU C++ 9.4.0, and CMake 3.20.5. The CPU reference had previously been checked
against OpenSSL BIGNUM; the device test does not link OpenSSL.
