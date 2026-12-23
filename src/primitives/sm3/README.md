# SM3 设备压缩原语

标量和跨消息向量压缩实现位于 `op_kernel/`，由 SM3 批量摘要服务调用。

`op_host/` 下的内部目标 `cann_crypto_sm3_cpu` 为 SM2 的 Host 消息验签提供增量 SM3，使用 secure-C 检查内存复制。依赖配置见 [SM2 构建说明](../../algorithms/signature/sm2/docs/build.md)。

设备端 `Context` 用于公开输入。SM2 私有 KDF 和认证使用 `BasicContext<true>`，复用同一压缩实现，并在作用域结束时清除自身持有的状态和消息扩展数组。
