# ML-DSA API

English | [简体中文](api.md)

Public header: `include/cann_crypto/ml_dsa.h`.

## Prototypes

```c
int32_t CannCryptoMlDsaGetSizes(CannCryptoMlDsaParam param, CannCryptoMlDsaSizes* sizes);
int32_t CannCryptoMlDsaGetWorkspaceSize(
    CannCryptoMlDsaParam param, uint32_t batch, uint32_t messageBytes, uint32_t contextBytes, uint64_t* workspaceBytes);
int32_t CannCryptoMlDsaKeyGen(
    CannCryptoMlDsaParam param, uint8_t* publicKeys, uint8_t* secretKeys, const uint8_t* seeds, uint32_t batch,
    void* workspace, uint64_t workspaceBytes, void* stream);
int32_t CannCryptoMlDsaSign(
    CannCryptoMlDsaParam param, uint8_t* signatures, const uint8_t* messages, uint32_t messageBytes,
    const uint8_t* contexts, uint32_t contextBytes, const uint8_t* secretKeys, const uint8_t* randomness,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);
int32_t CannCryptoMlDsaVerify(
    CannCryptoMlDsaParam param, int32_t* verifyStatus, const uint8_t* messages, uint32_t messageBytes,
    const uint8_t* contexts, uint32_t contextBytes, const uint8_t* publicKeys, const uint8_t* signatures,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);
```

## Parameters and Constraints

Key, signature, message, context, seed, and randomness buffers are contiguous device memory. Request `i` starts at `i * one-request length`. Every request in a batch uses the same `param`, and the message length and context length must also be the same.

- `param` must be `CANN_CRYPTO_ML_DSA_44`, `CANN_CRYPTO_ML_DSA_65`, or `CANN_CRYPTO_ML_DSA_87`.
- `batch` is in `[1, 16384]`.
- KeyGen `seeds` is `batch * 32` bytes.
- Sign `randomness` is `batch * 32` bytes.
- `messages` must not be null when `messageBytes > 0`. An empty message is allowed when `messageBytes == 0`.
- `contexts` must not be null when `contextBytes > 0`. `contexts` may be null when `contextBytes == 0`.
- `workspaceBytes` must be at least the value returned by `CannCryptoMlDsaGetWorkspaceSize`.
- Input and output buffers must not overlap.
- `workspace` and `stream` must not be null.

## Calls and Return Values

The caller initializes ACL, selects the current device, and supplies an ACL stream. The call launches kernels on that stream and returns after the computation has finished.

The API itself returns `CANN_CRYPTO_SUCCESS` on success. Per-request Verify accept or reject is written to `verifyStatus`; `0` means accept.

See [ml_dsa_batch_example.cpp](../examples/ml_dsa_batch_example.cpp) and [build_en.md](build_en.md).
