# 31-bit RNS 多项式算术原语（`rns_poly_fhe`）

简体中文 | [English](README_en.md)

## 概述

`rns_poly_fhe` 提供面向全同态加密（BGV / BFV / CKKS）的 31-bit 剩余数系（RNS）多项式算术 Ascend C 数学原语，工作在规范无符号 `uint32_t` 普通余数表示 `[0, q_l)` 下（奇数模数 `3 <= q_l < 2^31`，Barrett 倒数 `mu_l = floor(2^64 / q_l)`）。

组件定位于 `src/math/` 基础数学层，协议无关，不依赖上层方案状态、重线性化密钥管理或重缩放协议，可独立编译、测试并被多个 FHE 算法族复用。

## 已实现算子与参数范围

| 算子类别 | C 接口 | 数学定义（逐模数 `q_l`） | 优化路径 |
| --- | --- | --- | --- |
| 逐元素模加 / 模减 / 模乘 | `ascend_rns_poly_binary_u32` / `add` / `sub` / `mul` | `(a +- b) mod q_l`、`(a * b) mod q_l`，支持 `a_batch` / `b_batch` / `b_n` 广播 | 1024/256-lane AIV 向量内核（分段 Barrett：`ReduceBounded` / `ReduceProduct30` / 64-bit `Reduce`）+ 标量回退 |
| 标量常量乘 | `ascend_rns_poly_mul_scalar_u32` | `(a * c_l) mod q_l` | 无 64-bit 乘法链的 Shoup 向量常量乘 |
| 1 次密文同态加 / 减 | `ascend_rns_ct_add_u32` / `ascend_rns_ct_sub_u32` | `(a0 +- b0, a1 +- b1) mod q_l` | 1024/256-lane AIV 向量内核 |
| 1 次密文张量乘 / 平方（不含重线性化） | `ascend_rns_ct_mul_no_relin_u32` | `(a0*b0, a0*b1 + a1*b0, a1*b1) mod q_l`；`a0 == b0 && a1 == b1` 自动路由至融合平方内核 | 单遍融合 UB 内核：输入仅读一次，交叉项 64-bit 累加后单次约简；平方路径减少 50% 读取与 1 次宽乘 |
| RNS 密文-明文加权累加（MAC） | `ascend_rns_poly_mac_u32` | `out[c,l,i] = sum_t (x[t,c,l,i] * p[t,l,i]) mod q_l` | `terms <= 8 && q <= 2^29` 走 radix-`2^16` 延迟进位 `RnsSmallMac`；其余走防溢出分块 64-bit 累加 |
| KeySwitch 双键数字内积（可选仿射融合） | `ascend_rns_keyswitch_inner_product_u32` | `sum_d (x[b,d,l,i] * k_c[d,kl(l),i]) + [l < cur] * orig_c[b,l,i] * f_l mod q_l` | 单遍读取 `x` 累加双键 `k0/k1`，并可选融合 Shoup 仿射尾项 |

- **模数范围**：`1 <= limbs <= 128`，两两互素的奇数模数 `3 <= q_l < 2^31`。
- **多项式长度 `N`**：支持任意 `N >= 1`；当 `N % 1024 == 0` 时走 1024-lane 向量路径，`N % 256 == 0` 走 256-lane 向量路径，其余走 64 字节对齐标量回退路径。
- **支持芯片**：Ascend 910B（`ascend910b`）、Ascend 910_93（`ascend910_93`）、Ascend 950（`ascend950`）。
- **CANN 兼容**：同时支持 CANN 9.0+ 原生 `ASC` 语言编译与 CANN 8.3 `ascendc.cmake` 编译。

## 目录结构

```text
src/math/rns_poly_fhe/
├── CMakeLists.txt
├── LICENSE
├── README.md / README_en.md
├── cmake/npu_lib.cmake
├── op_host/
│   ├── rns_poly_fhe_ops.h          # 对外 C ABI
│   ├── rns_poly_fhe_internal.h     # 校验、Barrett/Shoup 与执行路径规划
│   ├── rns_poly_fhe_platform.h     # AIV 核数查询
│   ├── rns_poly_fhe_tiling.cpp
│   └── rns_poly_fhe_runtime.cpp    # Host 仿真与 Ascend 设备运行时
├── op_kernel/                      # 9 个单入口 AIV 内核 + 向量模算术头文件 + ASC 封装
├── examples/main.cpp               # 独立调用样例
└── tests/                          # Host UT、Python KAT 与 Ascend 设备 ST
```

## 编译与测试

### Host 单元测试（零 CANN 依赖）

```bash
bash build.sh -u --ophost --components=math/rns_poly_fhe
```

### Ascend 设备构建与系统测试

CANN 9.0+ 环境（自动检测原生 `ASC` 语言）：

```bash
source /path/to/cann-9.0.0/set_env.sh
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --pkg --components=math/rns_poly_fhe
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --st --components=math/rns_poly_fhe
```

CANN 8.3.x 环境（已在 Ascend 910B3 + CANN 8.3.RC1 实测通过）：

```bash
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S src/math/rns_poly_fhe -B build/rns_poly_fhe-st \
  -DCMAKE_BUILD_TYPE=Release \
  -DCANN_BUILD_DEVICE=ON \
  -DCANN_BUILD_TESTS=ON \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build/rns_poly_fhe-st -j8
ctest --test-dir build/rns_poly_fhe-st --output-on-failure -V
```

## 昇腾 910B3 实测结果

测试环境：Ascend 910B3（CANN 8.3.RC1），数据驻留设备（不含 H2D/D2H 拷贝），预热 3 次后取 15 次均值。参数为 `N = 65536`、`limbs = 16`（28-bit NTT 素数）、`batch = 4`（单分量张量 `4 * 16 * 65536 * 4 B = 16 MiB`）：

| 算子 / 路径 | 设备驻留均值时延 | 备注 |
| --- | ---: | --- |
| `ascend_rns_poly_add_u32` | 0.104 ms | 48 MiB 有效搬运（约 484 GB/s） |
| `ascend_rns_poly_mul_scalar_u32` | 0.145 ms | Shoup 向量常量乘，相对通用 `poly_mul` 加速 2.23x |
| `ascend_rns_poly_mul_u32` | 0.323 ms | 1024-lane `ReduceBounded` Barrett 向量乘 |
| 未融合 1 次密文张量乘（5 次 `binary` 调用） | 1.393 ms | 4 次 `poly_mul` + 1 次 `poly_add` 基线 |
| `ascend_rns_ct_mul_no_relin_u32`（融合单遍） | 0.479 ms | 相对未融合 5-kernel 路径加速 **2.91x** |
| `ascend_rns_ct_mul_no_relin_u32`（融合平方 `a == b`） | 0.412 ms | 相对未融合路径加速 **3.38x** |
| `ascend_rns_poly_mac_u32`（`terms = 8`，2 分量） | 0.341 ms | `RnsSmallMac` radix-`2^16` 延迟进位路径 |
| `ascend_rns_keyswitch_inner_product_u32`（`digits = 4`，`batch = 4`） | 0.726 ms | 单遍读取 `x` 累加双键 `k0/k1` |

正确性验证：上述 9 个内核（1024/256 向量路径与 `CANN_RNS_POLY_FHE_OPTIMIZED=0` 标量回退路径）均已在 Ascend 910B3 上通过全量差分测试，覆盖 9 个边界模数（`3`、`65537`、`268369921`、`536870909`、`536870923`、`1073479681`、`1431655757`、`1431655769`、`2147483647`）及极值余数（`0, 1, q/2, q-2, q-1`）。
