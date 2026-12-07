# ABI v3 两种验签

两个入口共用 VerifyInput（160 B）、mode、Blob 和 Results；地址空间按函数固定。公共结果仅 status 和 length=0，不暴露 projective 中间量。

| 环节 | VerifyDevice | VerifyCpuAssisted |
|---|---|---|
| 输入/blob/结果内容 | Device | Host |
| ZA/SM3（MESSAGE） | NPU | CPU |
| 规范、有限、在曲线上及 [n]P 校验 | NPU | NPU |
| [s]G+[t]P | NPU | NPU |
| 归一化与最终等式 | NPU | CPU 批量逆 Z² 与最终判断 |
| 调用者 stream | 必需，非空批 | 必需，非空批 |

两者同步返回，结果一致。CPU 预哈希不替代 NPU 公钥校验，无效/零分母不进入求逆积链。库内部 packet/limb 不安装。

两种模式均覆盖独立参考预期、边界、混合错误、输出保护及真实设备双流回归。验证方法见 [validation.md](validation.md)；实测性能及原始日志作为 PR 证据单独提供，不把不同版本或计时边界的数据混用。
