# ML-DSA 接口

简体中文 | [English](api_en.md)

公共头文件：`include/cann_crypto/ml_dsa.h`。

## 接口原型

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

## 参数与约束

所有密钥、签名、消息、context、seed 和 randomness 缓冲区都是当前设备上的连续内存。第 `i` 条请求从 `i * 单条长度` 开始。同一批次使用同一个 `param`，消息长度和 context 长度也必须相同。

- `param` 只能是 `CANN_CRYPTO_ML_DSA_44`、`CANN_CRYPTO_ML_DSA_65` 或 `CANN_CRYPTO_ML_DSA_87`。
- `batch` 范围为 `[1, 16384]`。
- KeyGen 的 `seeds` 长度为 `batch * 32` 字节。
- Sign 的 `randomness` 长度为 `batch * 32` 字节。
- `messageBytes > 0` 时 `messages` 不能为空；`messageBytes == 0` 时允许空消息。
- `contextBytes > 0` 时 `contexts` 不能为空；`contextBytes == 0` 时 `contexts` 可以为空。
- `workspaceBytes` 不得小于 `CannCryptoMlDsaGetWorkspaceSize` 的返回值。
- 输入、输出缓冲区不得重叠。
- `workspace` 和 `stream` 不能为空。

## 调用与返回

调用方先初始化 ACL、设置当前设备，并提供 ACL stream。接口在该 stream 上启动 kernel，返回时本次计算已经完成。

接口本身成功返回 `CANN_CRYPTO_SUCCESS`。Verify 的逐条接受或拒绝写在 `verifyStatus` 中，`0` 表示接受。

示例见 [ml_dsa_batch_example.cpp](../examples/ml_dsa_batch_example.cpp)，构建说明见 [build.md](build.md)。
