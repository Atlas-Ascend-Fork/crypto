# ML-KEM 接口

简体中文 | [English](api_en.md)

公共头文件：`include/cann_crypto/ml_kem.h`。

## 接口原型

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

## 参数与约束

所有密钥、密文、共享秘密和 coins 缓冲区都是当前设备上的连续内存。第 `i` 条请求从 `i * 单条长度` 开始。同一批次使用同一个 `param`。

- `param` 只能是 `CANN_CRYPTO_ML_KEM_512`、`CANN_CRYPTO_ML_KEM_768` 或 `CANN_CRYPTO_ML_KEM_1024`。
- `batch` 范围为 `[1, 65536]`。
- KeyGen 的 `coins` 长度为 `batch * 64` 字节。
- Encaps 的 `coins` 长度为 `batch * 32` 字节。
- `workspaceBytes` 不得小于 `CannCryptoMlKemGetWorkspaceSize` 的返回值。
- 输入、输出缓冲区不得重叠。
- `workspace` 和 `stream` 不能为空。

## 调用与返回

调用方先初始化 ACL、设置当前设备，并提供 ACL stream。接口在该 stream 上启动 kernel，返回时本次计算已经完成。

成功返回 `CANN_CRYPTO_SUCCESS`。参数错误、长度不足、缓冲区重叠和运行失败分别返回 `include/cann_crypto/cann_crypto.h` 中的错误码。

Decaps 在密文被改动时仍返回成功，共享秘密改为隐式拒绝值。私钥中的 `H(ek)` 与内嵌公钥不一致时，按 FIPS 203 第 7.3 节作为输入检查失败，接口返回错误。

示例见 [ml_kem_batch_example.cpp](../examples/ml_kem_batch_example.cpp)，构建说明见 [build.md](build.md)。
