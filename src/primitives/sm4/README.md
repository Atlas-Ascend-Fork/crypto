# SM4 端侧批加解密

公共 C 头文件为 `cann_crypto/sm4.h`，安装目标为 `CannCrypto::sm4`。库公开 `CannCryptoSm4EncryptBatchDevice` 和 `CannCryptoSm4DecryptBatchDevice`，通过 `mode` 选择 ECB、CBC、CFB128、OFB 或 CTR。每批包含同模式、同载荷长度的独立消息。

## 接口与缓冲区

`CannCryptoSm4Batch` 位于 Host。它引用的密钥、IV、输入、输出和逐条状态位于设备全局内存（GM）。调用方管理缓冲区和 ACL stream，接口在该 stream 上同步完成。密钥展开、CTR 计数器检查和加解密都在设备侧执行。

| 字段 | 约定 |
| --- | --- |
| `mode`、`batchSize`、`messageBytes` | 模式、消息条数、每条消息的字节数。 |
| `keys` | 每条密钥 16 字节，紧密排列。共用密钥时在各条密钥槽重复填入。 |
| `ivs` | 每条 IV 或初始计数器 16 字节，紧密排列。ECB 传 `NULL`。 |
| `input`、`output` | 基地址按 32 字节对齐，每条步长为 `messageBytes` 向上取整到 32 字节。只读取有效载荷。成功记录的输出对齐尾部清零。 |
| `outputCapacity` | 整个输出缓冲区的可写容量，至少为条数乘以步长。 |
| `status` | 按 `int32_t` 对齐的逐条状态数组，共 `batchSize` 个元素。 |

可写区必须与其他实参区域分离。载荷输出和每批密钥数组的字节数各自不得超过 `CANN_CRYPTO_SM4_MAX_BYTES`。空批可以省略缓冲和流。零载荷的非空批只需状态和流。

- ECB 和 CBC 只接受 16 字节整块，不添加或移除填充。
- CFB128、OFB、CTR 支持任意合法字节数。CFB 使用 128 位反馈。CTR 使用 128 位大端计数器，回绕记录返回 `COUNTER_OVERFLOW` 并保留整个输出槽。
- CBC 和 CFB 加密使用新的不可预测 IV。OFB 在同一密钥下使用唯一 IV，CTR 使用不重叠的计数器区间。这五种模式不提供认证。[SP 800-38A 模式与 IV 约定](https://csrc.nist.gov/pubs/sp/800/38/a/final)
- 先检查函数返回值，再检查逐条状态。函数返回 `SUCCESS` 后，只消费状态为 `SUCCESS` 的记录。参数错误在提交设备任务前返回；运行错误丢弃本次批结果。

下例用 CTR 加密。解密时使用相同密钥和初始计数器，并将输入指向密文、输出指向独立缓冲区。

```c
CannCryptoSm4Batch batch = {
    .mode = CANN_CRYPTO_SM4_CTR,
    .batchSize = record_count,
    .messageBytes = bytes_per_record,
    .keys = device_keys,
    .ivs = device_counters,
    .input = device_plaintext,
    .output = device_ciphertext,
    .outputCapacity = ciphertext_capacity,
    .status = device_statuses,
};
int32_t rc = CannCryptoSm4EncryptBatchDevice(&batch, stream);
if (rc == CANN_CRYPTO_SM4_SUCCESS) {
    /* Consume only records with CANN_CRYPTO_SM4_SUCCESS in device_statuses. */
}
```

## 设备实现

ECB、CTR、CBC 解密和 CFB128 解密按记录和分块分配给 AIV。CBC 加密、CFB128 加密及 OFB 在每条消息内延续反馈链；独立记录可由不同 AIV 并行处理。密钥展开和轮函数共用同一套无查表 S-box：把每个字节映射到 GF(16) 的二次扩域，在固定的位运算序列中求逆，再映射回 SM4 字节表示。轮函数单独执行 SM4 规定的异或和循环移位。S-box 的访存和控制流在源码中不依赖秘密输入。

密钥用独立的 32 字节设备本地缓冲暂存，展开后立即擦除整个缓冲。每条记录处理后擦除轮密钥，每核在最后一次搬出完成后擦除其载荷缓冲。这些擦除只覆盖正常执行的库内缓冲区；任务被设备强制中止时不能保证执行。调用方负责清理传入的 GM 缓冲。

Host 分别检查设备任务是否提交成功以及流同步结果。提交失败时等待已经入队的状态初始化，整批返回运行错误。

## 构建与验证

```sh
cmake -S src/primitives/sm4 -B build/sm4-host \
  -DCANN_BUILD_DEVICE=OFF -DCANN_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm4-host --parallel 3
cmake -E chdir build/sm4-host ctest -V --no-tests=error

source /path/to/cann/set_env.sh
cmake -S src/primitives/sm4 -B build/sm4-npu \
  -DCANN_BUILD_DEVICE=ON -DCANN_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_COMPUTE_UNIT=ascend910b -DCMAKE_ASC_RUN_MODE=npu
cmake --build build/sm4-npu --parallel 3
cmake -E chdir build/sm4-npu ctest -V --no-tests=error
cmake --install build/sm4-npu --prefix "$PWD/install/sm4"
```

测试使用 OpenSSL，设备安装库链接 CANN 与系统运行库。使用 `find_package(CannCryptoSm4 1 CONFIG REQUIRED)` 后链接 `CannCrypto::sm4`。正式五模式库使用 ABI 1（Linux SONAME 为 `libcann_crypto_sm4.so.1`）。C 源码调用名称不变；链接符号带 `V1` 后缀，避免旧实验库被误链接。头文件、构建配置和动态库须配套安装。

[端到端测试](tests/st/test_sm4.cpp)覆盖标准向量、S-box 全输入（每个字节通道）、OpenSSL 差分、参数及缓冲边界、五模式多消息和同批 CTR 回绕隔离。[Host 运行时单测](tests/ut/op_host/test_sm4_runtime.cpp)覆盖任务提交故障注入。
