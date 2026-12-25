# ML-KEM

English | [简体中文](README.md)

## Supported Products

| Product | Supported |
| --- | --- |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 training series / Atlas A3 inference series | × |
| Atlas A2 training series / Atlas A2 inference series | × |

The current implementation targets Ascend 950 and `dav-3510`. This component implements only the device-side equal-length batch path. It does not provide a single-request host software implementation.

## Function

Performs batched FIPS 203 ML-KEM-512, ML-KEM-768, and ML-KEM-1024 KeyGen, Encaps, and Decaps. Every request in a batch uses the same parameter set, and buffers are stored in request order.

The public header is `include/cann_crypto/ml_kem.h`. The caller owns every device buffer and supplies an ACL stream. The call launches kernels on that stream and returns after the computation has finished.

| Parameter set | k | Public key | Secret key | Ciphertext | Shared secret |
| --- | ---: | ---: | ---: | ---: | ---: |
| ML-KEM-512 | 2 | 800 | 1632 | 768 | 32 |
| ML-KEM-768 | 3 | 1184 | 2400 | 1088 | 32 |
| ML-KEM-1024 | 4 | 1568 | 3168 | 1568 | 32 |

Lengths are in bytes. KeyGen consumes 64 coin bytes per request. Encaps consumes 32 coin bytes per request.

## Parameters

| Parameter | Description |
| --- | --- |
| param | `CANN_CRYPTO_ML_KEM_512`, `768`, or `1024` |
| batch | Request count in `[1, 65536]` |
| publicKeys / secretKeys / ciphertexts / sharedSecrets | Contiguous device buffers; request i starts at `i * one-request length` |
| coins | `batch * 64` bytes for KeyGen, `batch * 32` bytes for Encaps |
| workspace / workspaceBytes | Device workspace; the length must be at least the value returned by `CannCryptoMlKemGetWorkspaceSize` |
| stream | ACL stream; must not be null |

## Constraints

- Input and output buffers must not overlap.
- `workspace` and `stream` must not be null.
- Decaps still returns success when the ciphertext is modified, and writes the implicit-rejection shared secret.
- If `H(ek)` in the secret key does not match the embedded public key, Decaps returns an input-check error as specified by FIPS 203 Section 7.3.
- This component does not depend on the ML-DSA component, and it does not call the public `src/math/ntt` or `src/primitives/keccak` operators.

## Usage

See [docs/api_en.md](docs/api_en.md) for prototypes, buffer layout, and return values. See [examples/ml_kem_batch_example.cpp](examples/ml_kem_batch_example.cpp) for a call example.

```c
CannCryptoMlKemGetSizes(param, &sizes);
CannCryptoMlKemGetWorkspaceSize(param, batch, &workspaceBytes);
CannCryptoMlKemKeyGen(param, publicKeys, secretKeys, coins, batch, workspace, workspaceBytes, stream);
CannCryptoMlKemEncaps(param, ciphertexts, sharedSecrets, publicKeys, coins, batch, workspace, workspaceBytes, stream);
CannCryptoMlKemDecaps(param, sharedSecrets, secretKeys, ciphertexts, batch, workspace, workspaceBytes, stream);
```

Return values follow `include/cann_crypto/cann_crypto.h`. Success is `0`. Invalid parameters, short buffers, overlapping buffers, and runtime failures use the error codes in that header.

## Directory Layout

- `op_host/`: parameter checks, workspace sizing, launch plans, and the device runtime.
- `op_kernel/`: ML-KEM batch kernels, plus the NTT, modular-arithmetic, and Keccak helpers used only by this component. Math and Keccak/SHA3 helper filenames use the `mlkem_ascend950_batch_` prefix and belong only to this component.
- `tests/ut/op_host/`: host unit tests that do not need an NPU.
- `tests/st/`: device-side functional tests, NIST ACVP KAT, and latency comparison.
- `docs/constant_time.md`: constant-time audit record.
- `tests/assets/`: NIST ACVP vectors for this ABI.
- `examples/`, `docs/`: call examples and component documents.

## Build and Test

Host and device build commands are in [docs/build_en.md](docs/build_en.md). The device test binaries are `test_ml_kem_device` and `test_ml_kem_kat`.
