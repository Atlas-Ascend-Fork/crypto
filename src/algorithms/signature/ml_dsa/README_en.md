# ML-DSA

English | [简体中文](README.md)

## Supported Products

| Product | Supported |
| --- | --- |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 training series / Atlas A3 inference series | × |
| Atlas A2 training series / Atlas A2 inference series | × |

The current implementation targets Ascend 950 and `dav-3510`. This component implements only the device-side equal-length batch path. It does not provide a single-request host software implementation.

## Function

Performs batched FIPS 204 ML-DSA-44, ML-DSA-65, and ML-DSA-87 KeyGen, Sign, and Verify. Every request in a batch uses the same parameter set, and the message length and context length must also be the same.

The public header is `include/cann_crypto/ml_dsa.h`. The caller owns every device buffer and supplies an ACL stream. The call launches kernels on that stream and returns after the computation has finished.

| Parameter set | (k, l) | Public key | Secret key | Signature |
| --- | --- | ---: | ---: | ---: |
| ML-DSA-44 | (4, 4) | 1312 | 2560 | 2420 |
| ML-DSA-65 | (6, 5) | 1952 | 4032 | 3309 |
| ML-DSA-87 | (8, 7) | 2592 | 4896 | 4627 |

Lengths are in bytes. KeyGen consumes a 32-byte seed per request. Sign consumes 32 randomness bytes per request. Verify writes one `int32` status word per request; `0` means accept.

## Parameters

| Parameter | Description |
| --- | --- |
| param | `CANN_CRYPTO_ML_DSA_44`, `65`, or `87` |
| batch | Request count in `[1, 16384]` |
| messages / messageBytes | Device message buffer; `messageBytes` is the same for the whole batch |
| contexts / contextBytes | Device context buffer; `contextBytes` is the same for the whole batch. When the context is empty, the pointer may be null and the length may be 0 |
| publicKeys / secretKeys / signatures | Contiguous device buffers; request i starts at `i * one-request length` |
| seeds / randomness | `batch * 32` seed bytes for KeyGen, `batch * 32` randomness bytes for Sign |
| verifyStatus | Verify output, one `int32` per request |
| workspace / workspaceBytes | Device workspace; the length must be at least the value returned by `CannCryptoMlDsaGetWorkspaceSize` |
| stream | ACL stream; must not be null |

## Constraints

- Input and output buffers must not overlap.
- `workspace` and `stream` must not be null.
- Message length and context length must be uniform across the batch.
- This component does not depend on the ML-KEM component, and it does not call the public `src/math/ntt` or `src/primitives/keccak` operators.

## Usage

See [docs/api_en.md](docs/api_en.md) for prototypes, buffer layout, and return values. See [examples/ml_dsa_batch_example.cpp](examples/ml_dsa_batch_example.cpp) for a call example.

```c
CannCryptoMlDsaGetSizes(param, &sizes);
CannCryptoMlDsaGetWorkspaceSize(param, batch, messageBytes, contextBytes, &workspaceBytes);
CannCryptoMlDsaKeyGen(param, publicKeys, secretKeys, seeds, batch, workspace, workspaceBytes, stream);
CannCryptoMlDsaSign(param, signatures, messages, messageBytes, contexts, contextBytes,
                    secretKeys, randomness, batch, workspace, workspaceBytes, stream);
CannCryptoMlDsaVerify(param, verifyStatus, messages, messageBytes, contexts, contextBytes,
                      publicKeys, signatures, batch, workspace, workspaceBytes, stream);
```

Return values follow `include/cann_crypto/cann_crypto.h`. Per-request Verify accept or reject is written to `verifyStatus`, not distinguished by the return value.

## Directory Layout

- `op_host/`: parameter checks, workspace sizing, launch plans, and the device runtime.
- `op_kernel/`: ML-DSA batch kernels, plus the NTT, modular-arithmetic, and Keccak helpers used only by this component. Math and Keccak/SHA3 helper filenames use the `mldsa_ascend950_batch_` prefix and belong only to this component.
- `tests/ut/op_host/`: host unit tests that do not need an NPU.
- `tests/st/`: device-side functional tests, NIST ACVP KAT, and latency comparison.
- `docs/constant_time.md`: constant-time audit record.
- `tests/assets/`: NIST ACVP vectors for this ABI.
- `examples/`, `docs/`: call examples and component documents.

## Build and Test

Host and device build commands are in [docs/build_en.md](docs/build_en.md). The device test binaries are `test_ml_dsa_device` and `test_ml_dsa_kat`.
