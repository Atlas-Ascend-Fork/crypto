# ML-KEM API

English | [简体中文](api.md)

Public header: `include/cann_crypto/ml_kem.h`.

## Prototypes

```c
int32_t CannCryptoMlKemGetSizes(CannCryptoMlKemParam param, CannCryptoMlKemSizes* sizes);
int32_t CannCryptoMlKemGetWorkspaceSize(CannCryptoMlKemParam param, uint32_t batch, uint64_t* workspaceBytes);
int32_t CannCryptoMlKemKeyGen(
    CannCryptoMlKemParam param, uint8_t* publicKeys, uint8_t* secretKeys, const uint8_t* coins, uint32_t batch,
    void* workspace, uint64_t workspaceBytes, void* stream);
int32_t CannCryptoMlKemEncaps(
    CannCryptoMlKemParam param, uint8_t* ciphertexts, uint8_t* sharedSecrets, const uint8_t* publicKeys,
    const uint8_t* coins, uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);
int32_t CannCryptoMlKemDecaps(
    CannCryptoMlKemParam param, uint8_t* sharedSecrets, const uint8_t* secretKeys, const uint8_t* ciphertexts,
    uint32_t batch, void* workspace, uint64_t workspaceBytes, void* stream);
```

## Parameters and Constraints

Key, ciphertext, shared-secret, and coin buffers are contiguous device memory. Request `i` starts at `i * one-request length`. Every request in a batch uses the same `param`.

- `param` must be `CANN_CRYPTO_ML_KEM_512`, `CANN_CRYPTO_ML_KEM_768`, or `CANN_CRYPTO_ML_KEM_1024`.
- `batch` is in `[1, 65536]`.
- KeyGen `coins` is `batch * 64` bytes.
- Encaps `coins` is `batch * 32` bytes.
- `workspaceBytes` must be at least the value returned by `CannCryptoMlKemGetWorkspaceSize`.
- Input and output buffers must not overlap.
- `workspace` and `stream` must not be null.

## Calls and Return Values

The caller initializes ACL, selects the current device, and supplies an ACL stream. The call launches kernels on that stream and returns after the computation has finished.

Success returns `CANN_CRYPTO_SUCCESS`. Invalid parameters, short buffers, overlapping buffers, and runtime failures return the error codes in `include/cann_crypto/cann_crypto.h`.

Decaps still returns success when the ciphertext is modified, and writes the implicit-rejection shared secret. If `H(ek)` in the secret key does not match the embedded public key, the call fails the FIPS 203 Section 7.3 hash check and returns an error.

See [ml_kem_batch_example.cpp](../examples/ml_kem_batch_example.cpp) and [build_en.md](build_en.md).
