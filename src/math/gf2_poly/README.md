# Gf2Poly

简体中文 | [English](README_en.md)

`Gf2Poly` 组件提供二元有限域多项式环 `GF(2)[x]` 上的原生 Ascend C 批量无进位乘法与首一多项式模约简实现，服务于 AES-GCM（GHASH）、XTS-AES、CRC-64、二元域椭圆曲线及后量子编码密码等密码原语与算法组件。

组件采用原生 Ascend C Kernel 直调架构，不引入 ACLNN 注册或 PyTorch 依赖。

## 算法状态与支持规格

- **实现状态**：已支持 Ascend 910B（`ascend910b`）及 Atlas A3（`ascend910_93`）AIV Vector 原生直调与 Host 独立参考实现。
- **多项式位宽 `mBits`**：`8`、`32`、`64`、`128`、`256`（对应字节宽度 `w = m / 8`，取值为 `1`、`4`、`8`、`16`、`32`，小端字节序编码）。
- **计算模式 `Gf2PolyMode`**：
  - `Mul`（`0`）：批量无进位乘法 `Z_i(x) = A_i(x) * B_i(x)`，输入形状 `(n, w)`，输出形状 `(n, 2w)`。
  - `MulReduce`（`1`）：融合无进位乘法与模约简 `Y_i(x) = (A_i(x) * B_i(x)) mod P(x)`，输入形状 `(n, w)`，输出形状 `(n, w)`。
  - `Reduce`（`2`）：批量双倍宽多项式模约简 `Y_i(x) = T_i(x) mod P(x)`，输入形状 `(n, 2w)`，输出形状 `(n, w)`。
- **批次规模 `n`**：`1 <= n <= 1048576`（`2^20`），支持任意奇素数批次与任意非 32 字节对齐的设备内存切片。
- **模多项式 `modPoly`**：长度 `w + 1` 字节的小端编码首一 `m` 次多项式（最高字节 `modPoly[w] == 1`），支持任意稀疏（三项式、五项式）或稠密首一多项式。

## 目录

| 目录 | 职责 |
| --- | --- |
| `op_host/` | 参数与缓冲区边界检查、24 路专业化 Tiling、运行时直调启动与独立 CPU 参考实现 |
| `op_kernel/` | Kernel 模板分发入口、各字长无进位乘法与模约简实现头文件、共享 Tiling 数据结构 |
| `tests/ut/op_host/` | 无需昇腾设备的 Host 参数校验、KAT 标准向量与 24 路 Tiling 单元测试 |
| `tests/st/` | 真实昇腾设备端到端差分测试（覆盖全位宽、全模式、稠密模多项式、非对齐地址与越界金丝雀校验） |
| `examples/` | 设备内存与 ACL stream 管理的原生调用示例 |
| `cmake/` | 设备直调共享库构建与头文件安装规则 |

## 构建与验证

以下命令均从仓库根目录执行。纯 Host 库与单元测试仅依赖 C++17 编译器与 CMake 3.16+：

```bash
bash build.sh -u --ophost --components=math/gf2_poly
```

加载 CANN 环境后构建设备库并运行真实设备系统测试（ST）：

```bash
source /path/to/cann/set_env.sh
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --pkg --components=math/gf2_poly
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --st --components=math/gf2_poly
```

已在真实 Ascend 910B4 设备上通过 140 组 NPU 端到端差分测试（覆盖全部 24 条 Tiling 路由、AES/GHASH 标准向量、稠密随机首一模多项式、非 32 字节对齐全局内存偏移及前后哨兵字节完整性检查）。

## 内部接口约定

源码头文件 [op_host/gf2_poly_internal.h](op_host/gf2_poly_internal.h) 中的 `Gf2PolyParams`、`Gf2PolyBuffers`、`PrepareGf2PolyLaunch`、`LaunchGf2Poly` 与 `ComputeGf2PolyReference` 为数学层内部 C++17 接口，不属于顶层 `include/cann_crypto/` 对外承诺兼容的公共 C ABI。调用方持有设备全局内存（GM）缓冲区与 `aclrtStream`；`LaunchGf2Poly` 仅向指定流异步入队核函数而不主动同步，输出缓冲区 `y` 不得与当前模式所需的只读输入缓冲区重叠。设备构建安装时，内部头文件安装至 `<安装前缀>/include/cann_crypto/gf2_poly/gf2_poly_internal.h`。

本组件面向高吞吐代数运算设计：模约简路径根据公开参数 `modPoly` 选择特化核函数，并在通用稠密模多项式路径中使用 UB 查表（`vgatherb`），尚未针对秘密操作数做机器码常数时间或侧信道安全认证。
