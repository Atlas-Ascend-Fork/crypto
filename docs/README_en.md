# Documentation Index

English | [简体中文](README.md)

- Documentation closely tied to code, such as algorithm interfaces and examples, is stored alongside the corresponding code.

## Component Documentation

| Component | Usage and Interfaces | Tests and Examples |
| --- | --- | --- |
| AES | [Overview](../src/primitives/aes/README_en.md), [CTR](../src/primitives/aes/docs/ctr/README_en.md), [GCM](../src/primitives/aes/docs/gcm/README_en.md) | [Native example](../src/primitives/aes/examples/README_en.md), [PyTorch examples](../torch_extension/examples/README_en.md) |
| AICE | [Overview](../src/algorithms/cipher/aice/README_en.md) | [Tests](../src/algorithms/cipher/aice/tests/README_en.md) |
| Gf2Poly | [Overview](../src/math/gf2_poly/README_en.md) | [Tests](../src/math/gf2_poly/tests/) |
| Keccak | [Overview](../src/primitives/keccak/README_en.md), [Build and Run](../src/primitives/keccak/docs/build_en.md), [Direct kernel interface](../src/primitives/keccak/docs/kernelLaunch_en.md) | [Tests](../src/primitives/keccak/tests/README_en.md) |
| NTT | [Overview](../src/math/ntt/README_en.md) | [Tests](../src/math/ntt/tests/README_en.md) |
| SHAKE | [Overview](../src/algorithms/hash/shake/README_en.md), [Build and Run](../src/algorithms/hash/shake/docs/build_en.md), [Direct kernel interfaces](../src/algorithms/hash/shake/docs/kernelLaunch_en.md) | [Tests](../src/algorithms/hash/shake/tests/README_en.md) |
| SM2 | [Overview](../src/algorithms/signature/sm2/README_en.md) | [Installed C example](../src/algorithms/signature/sm2/examples/README.md) |
| SM3 | [Overview](../src/algorithms/hash/sm3/README_en.md) | [Installed C example](../src/algorithms/hash/sm3/examples/hash.c), [C reference](../src/algorithms/hash/sm3/tests/assets/reference/sm3_ref.c) |
| SM4 | [Overview (Chinese)](../src/primitives/sm4/README.md) | [Tests](../src/primitives/sm4/tests/) |

## Repository Directory Guides

- Interfaces and layers: [public C headers](../include/cann_crypto/), [component organization](component_layout_en.md), [mathematical engine](../src/math/), [cryptographic primitives](../src/primitives/), and [algorithm services](../src/algorithms/).
- Development and validation: [tests](../tests/README_en.md), [benchmarks](../benchmarks/README_en.md), and [utility scripts](../scripts/README_en.md).
