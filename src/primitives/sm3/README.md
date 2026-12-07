# SM3 设备压缩原语

标量和跨消息向量压缩实现位于 `op_kernel/`，由 SM3 批量摘要服务调用。

The internal `cann_crypto_sm3_cpu` target supports incremental SM3 hashing for SM2 message verification on the host.

SM2 security-v1 uses the installed secure-C library for the internal CPU hash's checked memory copies. Configure its location as described in the SM2 build guide. Device `Context` remains the public-input default; `BasicContext<true>` reuses the same compression implementation with owned-state/schedule erasure for private SM2 KDF and authentication.
