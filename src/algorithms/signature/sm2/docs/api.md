# SM2 ABI v3 接口与 v2 迁移

实际声明以 `include/cann_crypto/sm2.h` 为准。0.3.2 security-v2 保留 ABI v3，已于 2026-12-03 在 Ascend 910B3 / CANN 9.0.0 上验证，结果与范围见 [验证说明](validation.md)。

## 形参与地址空间

共同顺序：inputs、count、必要 mode、blob、必要 output、results、stream。VerifyDevice/VerifyCpuAssisted 为 6 参数、SignBatchDevice 为 7 参数、EncryptBatchDevice/DecryptBatchDevice 为 6 参数；公共函数名字保持五项，声明与 v2 不兼容。

| 参数 | 约定 |
|---|---|
| inputs | 连续的操作专用记录，实际容纳 count 条 |
| count | uint32_t，保持 MAX_BATCH_COUNT=19173961；内部及字节范围另受限制 |
| mode | 仅签名/验签：DIGEST=0 或 MESSAGE=1，同批同模式 |
| blob | Host Blob 描述符，含 const uint8_t* data、uint64_t size（字节） |
| output | Host Output 描述符，含 uint8_t* data、uint64_t size/stride（字节）；只用于签名/加解密 |
| results | Host Results 描述符，含 Result* data、uint64_t capacity（条数），capacity≥count |
| stream | 非空批须有效 ACL 流；调用者拥有当前设备、上下文与流 |

Device 入口的 inputs、blob.data、output.data、results.data 为 Device 内存；CPU 辅助的 inputs/blob.data/results.data 为 Host。描述符自身一律在 Host。const 描述符不等于其输出 data 只读。

## 记录

| 记录 | 字节数 / 字段偏移 |
|---|---|
| VerifyInput | 160：publicKey=0，signature=64，input=128 |
| SignInput | 64：privateKey=0，input=32 |
| EncryptInput | 96：publicKey=0，plaintext=64，reserved=72 |
| DecryptInput | 64：privateKey=0，ciphertext=32，reserved=40 |
| Result | 32：status=0，length=4，reserved=8 |

publicKey 是 64 字节大端 x\|\|y，无 04；signature 是 64 字节 r\|\|s，无 DER；privateKey/digest 均为 32 字节大端。元数据要求小端 64 位 ABI。

`Slice={uint32_t offset,length}` 引用 blob。`input` 是 32 字节 union：DIGEST 直接使用 digest[32]；MESSAGE 使用 id/message 两个 Slice 加 reserved[4]。DIGEST 的全部 32 字节都可非零，不解释 MESSAGE 预留字。加解密记录各有 reserved[6]。所有实际存在的 reserved 必须为零，非零拒绝该行。

ID 显式，标准默认 ID 需传入 16 字节 `1234567812345678`。空 ID 与默认 ID 不同，最长 8191 字节。空消息允许签名/验签，空明文不允许加密。MESSAGE 签名从私钥导出公钥。签名私钥 1..n−2，解密 1..n−1。

## 容量、结果与错误

Device 记录/结果/输出基址 32 字节对齐，stride 为 32 的正整数倍；blob 字节对齐，Host 辅助数组按普通 C 类型对齐。每个输入/blob/output/活动结果范围须适合 UINT32_MAX 字节；内部 packet/workspace 继续独立检查。size/stride 超范围返回 BATCH_TOO_LARGE，计算使用宽整数避免溢出。可写结果、输出不得与输入/blob/任何 Host 描述符或彼此重叠。

MESSAGE 和加解密要求 Blob 描述符；size=0 时 data 可 NULL。DIGEST 可 blob=NULL；提供的描述符仍检查。非空调用需 inputs、results、results.data、stream；私钥操作还需 output 和 output.data。输出 size 至少 count×stride。count=0 先检查签名/验签 mode，再接受所有 NULL 指针/流且不读描述符。CPU-only 构建仅支持空调用，非空返回 NOT_SUPPORTED。

第 i 个输出槽为 data+i×stride。签名成功 length=64；加密格式 04\|\|C1.x\|\|C1.y\|\|C3\|\|C2，length=97+M；解密 length=M，检查 C1 和 C3 后才写明文。成功写入可对最后一个 32 字节块补零，读取 length 字节即可。失败行 length=0，输出槽保留。验签 length 始终为 0。

批级错误保持 0 SUCCESS、1 BAD_ARGUMENT、3 NOT_SUPPORTED、4 ALLOCATION_FAILURE、5 RUNTIME_FAILURE、6 BATCH_TOO_LARGE；编号 2 UNSUPPORTED_VERSION 保留且本版不主动产生。没有逐调用版本字段，ABI 由包/SONAME 隔离。

逐行状态保持 0 OK、1 INVALID_KEY、2 INVALID_PUBLIC_KEY、3 INVALID_INPUT、4 ID_TOO_LONG、5 INPUT_TOO_LONG、6 BUFFER_TOO_SMALL、7 AUTHENTICATION_FAILED、8 CRYPTO_FAILURE、9 INVALID_SIGNATURE。解密无效 C1 的既有路径返回 INVALID_INPUT。整批返回 0 后仍需逐条检查；混合坏记录不影响其他行。对齐合法且总容量足够、但某行槽不足时，是逐行 BUFFER_TOO_SMALL。

批级参数错不发布输出；运行错后丢弃整批 Device 输出；CPU 辅助在全调用成功后提交结果，批级失败时保留原 Host 结果。独立流、互不重叠的写范围可并发；所有调用同步返回。

## v2 迁移

1. 同时更新头与库，重新编译。包为 0.3.2、SONAME 3（Linux 导出版本 CANN_CRYPTO_SM2_3），不将 .2 人工软链到 .3，不提供旧签名别名。
2. 删除公共 Request/Input 的使用。输入按 VerifyInput/SignInput/EncryptInput/DecryptInput 重建，不能强转旧 224 字节记录。
3. v2 digest 移至 input.digest；idOffset/idLength 移至 input.message.id；消息切片移至 input.message.message；加解密切片移至 plaintext/ciphertext。
4. bytes/blobBytes 移至 Blob；output/outputBytes/outputStride 移至 Output；results/resultCapacity 移至 Results。验签移除 output，cipher 移除 mode。
5. structSize/version/request.reserved 不再填写；count 转 uint32_t 前检查上限。旧运行时版本拒绝由新包/动态库版本隔离替代。
6. 原始签名、密文及 Result 格式保持。应用负责清理自己的私钥和明文缓冲；库清理自身持有的 nonce 及其他敏感临时数据，具体范围见[验证说明](validation.md)。

[纯 C 示例](../examples/sm2.c) 演示五入口；应用自有 DeviceCall 只做搬运，不属于安装 API。性能工具须重新适配 v3 后才能测量；本版没有性能数据。
