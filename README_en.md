<div align="center">

# crypto

English | [简体中文](README.md)

[![license](https://img.shields.io/badge/license-CANN_Open_2.0-blue.svg)](LICENSE)
[![contributing](https://img.shields.io/badge/Contributing-teal)](CONTRIBUTING_en.md)
[![SIG](https://img.shields.io/badge/SIG-crypto-yellow)](https://gitcode.com/cann/community/blob/master/CANN/sigs/crypto/README.md)

</div>

---

## 🔥 Latest News

- [2026/12] Added `Gf2kMulSquare` for batched multiplication and squaring over `GF(2^8)` and `GF(2^128)`.
- [2026/12] Added `BitPlaneTransform` for lossless conversion between byte matrices and bit planes.
- [2026/12] Added experimental `ML-KEM` and `ML-DSA` batch kernels for Ascend 950.
- [2026/12] Added `Gf2Poly` for batched carryless multiplication, modular reduction, and modular multiplication of binary polynomials.
- [2026/12] Added the `SM4` operator for batched encryption and decryption on the device in five modes.
- [2026/12] Added `SM2` batch APIs for signing, verification, encryption, and decryption.
- [2026/11] Added support for computing `SM3` message digests in batches on the device.
- [2026/11] Introduced the `AICE` stream cipher operator with 256-bit keys, 96-bit IVs, parallel batch processing, and in-place encryption and decryption.
- [2026/09] Introduced the number-theoretic transform (`NTT`) operator for general RNS computations and the transforms used in ML-KEM and ML-DSA.
- [2026/09] Added the `Keccak-f[1600]` permutation operator to run 24 rounds on batches of 1600-bit states.
- [2026/09] Added support for `SHAKE128/256` with a caller-specified output length for batches of equal-length messages.
- [2026/09] Added `AES-CTR` and `AES-GCM` encryption.
- [2026/07] Initialized the crypto repository.

## 🚀 Overview

crypto is the [CANN](https://hiascend.com/software/cann) (Compute Architecture for Neural Networks) library for cryptographic operators and algorithms on Ascend NPUs. It supports device-side data protection and batched cryptographic operations. The project aims to support Chinese and international cryptographic algorithms for encryption, decryption, hashing, digital signatures, and key establishment. The library has three layers: basic mathematical operations, cryptographic primitives, and algorithm services. Algorithm families can share the underlying operators and primitives.

## 📌 Version Compatibility

The current development baseline is **CANN 9.0.0**.

## 🛠️ Prerequisites

Install the NPU driver and CANN packages before building the components. To use the optional [PyTorch integration](torch_extension/README_en.md), install compatible versions of `torch` and `torch_npu`, then install the build and test packages in [requirements.txt](torch_extension/requirements.txt).

Load the CANN environment in the terminal you will use for the build. Adjust the path below to match your installation.

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
```

The community also provides the [CANNLab online environment](https://gitcode.com/org/cann/cannlab/environment), which includes a matching CANN installation.

## ⬇️ Get the Source

```bash
git clone https://gitcode.com/cann/crypto.git
```

> Skip this step if you have already downloaded the source.

## 🔨 Build and Validate

The native components share a CMake project at the repository root. Use `build.sh` to build and test them, or configure CMake directly.

```bash
# Build all components
bash build.sh --pkg

# Build one component
bash build.sh --components=primitives/aes --pkg

# Run unit tests
bash build.sh -u --ophost      # op_host layer; no Ascend hardware required
bash build.sh -u --opapi       # Reserved layer (fails when run alone because it has no tests)
bash build.sh -u --opkernel    # CPU Kernel UT; requires CANN and ABI-compatible GTest
bash build.sh -u               # All unit-test layers
bash build.sh --st             # Device system tests; requires Ascend hardware

# Show all options
bash build.sh -h
```

The following commands build AICE and SM2 on the host. SM2 requires an installed secure-C library. Use `-DCANN_SECUREC_ROOT=<prefix>` to specify its location. Omit `CANN_CRYPTO_COMPONENTS` to build all native components. For a device build, load CANN and add `-DCANN_BUILD_DEVICE=ON -DASCEND_COMPUTE_UNIT=ascend910b`.

```bash
cmake -S . -B build/host-example -DCMAKE_BUILD_TYPE=Release \
    -DCANN_CRYPTO_COMPONENTS="algorithms/cipher/aice;algorithms/signature/sm2"
cmake --build build/host-example --parallel
(cd build/host-example && ctest --output-on-failure)
```

- To use PyTorch, follow the [PyTorch integration build instructions](torch_extension/README_en.md) to build and install the wheel separately.
- When developing a component, see [Component Organization](docs/component_layout_en.md) for the directory layout, host and kernel responsibilities, and test categories.

## 📂 Repository Layout

```text
crypto/
├── include/cann_crypto/   # Stable public C ABI; the only interface boundary with a compatibility promise
├── src/
│   ├── common/            # Shared device headers for compiler qualifiers and memory zeroing
│   ├── math/              # 256-bit integers and modular arithmetic, elliptic curves, NTT/RNS, and 32-bit vector operations
│   ├── primitives/        # Cryptographic primitives: block ciphers, stream ciphers, permutations, and related building blocks
│   └── algorithms/        # Algorithm services: organized by use, including hashing, encryption, and signing
├── torch_extension/       # Optional PyTorch integration, built separately using the native components
├── tests/                 # Repository regressions (ut/common) and shared CPU model (device_model)
├── benchmarks/            # Benchmarks
├── scripts/               # Repository-wide tooling notes
├── docs/                  # Design and interface documentation
└── build.sh               # Unified build and test entry point
```

Dependencies flow only downward: `algorithms/` and `primitives/` do not implement mathematical operations themselves and instead use `math/`; algorithm families do not depend on one another.

## 📖 Guides

- [Contributing guide](CONTRIBUTING_en.md): contribution workflow, code placement, deliverables, and review rules.
- [Documentation index](docs/README_en.md): design and interface documentation.

## 💬 More Information

- [Contributing guide](CONTRIBUTING_en.md)
- [Security statement](SECURITY_en.md)
- [License](LICENSE)
- [SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/crypto)
- [Committer list](https://gitcode.com/cann/community/blob/master/CANN/sigs/crypto/README.md#committer-%E5%88%97%E8%A1%A8)

### Crypto SIG Discussion Group

Scan the QR code to add the group administrator on WeChat and request to join the Crypto SIG discussion group for technical discussions and community collaboration. You are also welcome to contact the administrator with questions about contributing, code reviews, or pull request merging.

<img src="docs/images/wechat-group.png" alt="QR code for the Crypto SIG WeChat group administrator" width="260" />

---

This project's functionality and documentation are being updated continually. Follow the latest release for changes.

- **Report problems:** open an [Issue](https://gitcode.com/cann/crypto/issues) on GitCode.
- **Community discussion:** join the crypto SIG [monthly meeting](https://gitcode.com/cann/community/tree/master/CANN/sigs/crypto) or discuss topics in [Issues](https://gitcode.com/cann/crypto/issues).
