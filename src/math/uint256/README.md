# uint256 数学组件

状态：已实现可移植 C++17 CPU 数学组件，提供独立组件 CMake。内部接口位于
`uint256_internal.h`，实现位于 `op_host/uint256_cpu.cpp`。生产库只依赖标准库。
这是可变时间的正确性参考实现，尚不满足处理私钥所需的常数时间要求。
已新增 Ascend C 的原始加减、完整乘积、模运算和求逆内部实现。
910B3 已通过原始加减、模运算及 SM2 集成核对；性能优化和稳定公共 ABI 尚未实现。

## 数据表示与接口

`Uint256` 使用 8 个 `uint32_t`，低位 limb 在前；`Uint512` 使用 16 个 limb。
外部字节序统一为大端。使用固定长度数组转换，避免对齐和主机字节序假设。

| 接口 | 语义 |
| --- | --- |
| `FromBigEndian` / `ToBigEndian` | 32 字节输入转换；256/512 位大端输出 |
| `IsZero` / `Compare` | 判零；返回 -1、0 或 1 |
| `Add` / `Subtract` | 输出低 256 位，并返回进位/借位 0 或 1 |
| `Multiply` | 完整 512 位乘积，不截断 |
| `Reduce` | 256/512 位整数约减 |
| `AddMod` / `SubtractMod` | 模加法/减法 |
| `MultiplyMod` / `SquareMod` | 模乘法/平方 |
| `InverseMod` | 奇数模数下的模逆；不要求模数为素数 |

模运算接受任意 256 位输入，包括大于等于模数的输入；成功结果在 `[0, m)`。
模数 0 返回 `InvalidModulus`；模数 1 的约减、加减乘平方结果为 0。
求逆只接受大于 1 的奇数模数；不互素返回 `NotInvertible`。
错误保持输出原值。输出可以与任意 `Uint256` 输入共用同一对象，包括模数。
所有函数不分配动态内存；调用方不得无同步地并发修改共享输入/输出。

## 实现依据

- 加减法按 32 位 limb 逐项传播进位/借位。
- 乘法采用学校式乘法，以 `uint64_t` 保存每次乘加和进位；无需 `__int128`。
- 约减采用逐位长除法，显式保留中间第 257 位。
- 模逆采用二进制扩展 GCD，并对系数执行模减法及模除以 2。
  奇数系数加模数再右移时保留进位。

数学组件不依赖算法服务的类型。SM2 的 p、n 字定义集中在本目录的
`sm2_modulus_words.h`，算法层参数及设备工厂共同引用，数学层不引用算法层头文件。

## 共享设备路径

`op_kernel/vector/` 保存验签使用的向量位操作、稀疏 16 位表示与模 p 算术；
旧算法目录仅转接到这里。`op_kernel/sm2_secret_montgomery.h` 是新增的内部秘密值路径，
沿用同一 `Uint256` 存储及原始加减、完整 512 位乘积，补充固定流程的模 p/n Montgomery 运算。
它以 16 位数位执行 REDC，输入要求规范化，求逆只用于固定素数 p/n；
不替换上述可变时间通用参考接口。完整 256 位输入的规范化依赖 p/n 大于 2^255。

这两个路径的表示和适用输入不同，不能直接互换中间值。
签名、加密、解密共同调用秘密值路径，不在各算法目录复制数学运算。
源码固定流程不构成机器码常数时间或侧信道安全认证。

## 编译与验证

在仓库根目录执行无外部依赖的构建：

```bash
cmake -S src/math/uint256 -B build/uint256-default \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/uint256-default --parallel 4
cmake -E chdir build/uint256-default ctest --output-on-failure --no-tests=error
```

独立 OpenSSL 差分默认关闭，显式开启后要求 OpenSSL 1.1.1 或更新版本：

```bash
cmake -S src/math/uint256 -B build/uint256-cpu \
  -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON \
  -DCRYPTO_UINT256_OPENSSL_TESTS=ON
cmake --build build/uint256-cpu --parallel 4
cmake -E chdir build/uint256-cpu ctest --output-on-failure --no-tests=error
```

macOS Homebrew 环境可额外指定 `-DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3`。
只有差分测试链接 `OpenSSL::Crypto`，生产计算不会调用 OpenSSL。
通过仓库根目录的 CMake 构建时，使用 `-DCANN_CRYPTO_COMPONENTS=math/uint256` 选择本组件，并沿用相同的差分测试开关。

测试覆盖：

- 显式字节序答案、全宽加减进位链、`(2^256-1)^2` 的完整乘积。
- 每个比特位置的进位/借位边界，p/n 附近的模回绕、零和非规范输入。
- 输入/输出共用对象、错误保持输出、模逆不存在及非法模数。
- 模数 1–63 下的独立机器整数计算及 gcd 核对，包括偶数与合数。
- 与 OpenSSL BIGNUM 对照原始加减乘、256/512 位约减、模加减乘平方与逆。
- OpenSSL curveSM2 的 p、n 与算法层常量核对。
- 固定种子 `0x534d3202` 的随机输入、不同宽度/奇偶性的随机模数。

2026-10-13 本机验证：ARM64 macOS、AppleClang 21，基础测试 28,768 项检查通过；
OpenSSL 3.6.4 差分 2,926 组通过，其中求逆检查 686 组；
AddressSanitizer + UndefinedBehaviorSanitizer 两组测试通过。
Release 默认配置的一组测试通过。

2026-10-13，CPU 实现在 CANNLab Linux ARM64 上通过基础与 OpenSSL 差分。
2026-10-19，原始加减法在真实 Ascend 910B3 / CANN 9.0.0 上通过验证，
包括 36 组配置、4,142 组输入、25,104 次记录比较，以及完整的进位/借位与输出共用检查。
设备实现为标量正确性基线，不代表已有加速收益。独立设备测试、限制和复跑命令见
[设备测试说明](tests/device/README.md)；默认 CPU 构建不要求安装 CANN。

完整设备数学基线与 SM2 集成测试见 [NPU 分层验证说明](../../algorithms/signature/sm2/tests/npu/README.md)。
原始加减法独立工程仍可用于最小内存/算术链路验证。
