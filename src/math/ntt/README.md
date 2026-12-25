# NTT

简体中文 | [English](README_en.md)

NTT 组件使用原生 Ascend C Kernel 直调。Host 负责参数检查、Tiling 和启动，设备侧保留通用 NTT、four-step 和 PQC 路径的分文件实现。目录分层不引入 ACLNN 注册或 PyTorch 依赖。

## 目录

| 目录 | 职责 |
| --- | --- |
| `op_host/` | 参数和缓冲区检查、Tiling、运行时启动、内部 C++ 接口（`ntt_internal.h` / `ntt_fhe_internal.h`）、31-bit FHE C ABI（`ntt_fhe_ops.h`）及数据布局工具 |
| `op_kernel/` | 通用/PQC Kernel 入口与实现；`op_kernel/fhe/` 存放 31-bit 负循环 FHE NTT/INTT Scalar/Vector/Cube/MIX 内核、`.asc` 启动封装与预生成调度头（`op_kernel/fhe/generated/`） |
| `tests/ut/op_host/` | 不需要 CANN 的 Host、数据生成器、命令行回归与 FHE NTT/INTT KAT/SSA 代码生成测试 |
| `tests/ut/op_kernel/` | 使用 tikicpulib 执行真实 Kernel 的 CPU 单元测试 |
| `tests/st/` | 原生接口的设备端到端正确性测试入口（覆盖 PQC/28-bit RNS 与 31-bit FHE NTT/INTT） |
| `tests/assets/` | 固定的生成器 golden 摘要（`ntt_data_golden.json` 与 `ntt_fhe_kat_golden.json`） |
| `examples/` | 设备内存和 stream 管理、原生调用示例（`main.cpp` 与 `fhe_main.cpp`） |
| `scripts/` | 示例和测试共用的数据生成、比较和性能验收脚本；`scripts/fhe_codegen/` 存放 FHE Vector SSA 调度代码生成器 |
| `cmake/` | 设备构建、安装和打包逻辑（支持 CANN 9.0+ 原生 ASC 及 FHE 路径的 CANN 8.3 `ascendc.cmake`） |

`op_kernel/ntt.cpp` 是薄入口，具体计算继续按职责拆分：`ntt_device_pqc.hpp` 处理 PQC 路径，`ntt_device_subntt.hpp` 处理子 NTT，`ntt_device_phase2.hpp` 处理 four-step 第二阶段，`ntt_device_merge.hpp` 处理合并。无需把这些实现拼接成单个文件。

## 构建与调用

以下命令均从仓库根目录执行。Host 库和测试仅需要 C++17 编译器、CMake 3.16+ 和 Python 3.9+：

```bash
cmake -S src/math/ntt -B build/ntt-host -DCANN_BUILD_TESTS=ON
cmake --build build/ntt-host -j 4
cmake -E chdir build/ntt-host ctest -L host_ut --output-on-failure
```

设备构建使用 CANN 9.0.0 的原生 ASC CMake 接口，与 AES、Keccak、SHAKE 一致。`ASCEND_COMPUTE_UNIT` 默认为 `ascend910b`（A2），A3 使用 `ascend910_93`；两者均编译为 `dav-2201`，无需单独设置 NTT 的 `SOC_VERSION`。

```bash
source /path/to/cann-9.0.0/set_env.sh
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --pkg --components=math/ntt
ASCEND_COMPUTE_UNIT=ascend910b bash build.sh --st --components=math/ntt
# A3：将 ascend910b 改为 ascend910_93；可同时选择 AES、Keccak、SHAKE。
```

独立脚本使用相同的目标参数，`-v` 优先于环境变量：

```bash
bash src/math/ntt/run.sh --stage build -r npu -v ascend910b -i /path/to/cann-9.0.0
bash src/math/ntt/run.sh --stage env -v ascend910_93 -i /path/to/cann-9.0.0
```

`--stage env` 显示 SDK、架构族和编译架构，不构建、不查询设备。旧调用中的 `Ascend910B3` 等完整型号仍作为对应架构族的别名接受。真机测试会校验设备与目标架构族是否匹配。`sim` 使用 Ascend910B1 模型，运行 `-r sim -v ascend910b`；仿真型号与设备编译目标分别处理。

Host 实现编译为 `cann_crypto_ntt`；设备库 `cann_crypto_ntt_device` 通过 `.asc` 包装以 `<<<...>>>` 调用 Kernel。`op_kernel/ntt.cpp` 与 CPU Kernel UT 共用，不再使用 `ascendc_library` 或生成的 `aclrtlaunch_ntt.h`。根目录设备测试通过 CTest 运行已构建的示例，覆盖 ML-KEM、ML-DSA、RNS 及启动错误返回。

源码头文件 [op_host/ntt_internal.h](op_host/ntt_internal.h) 中的 `NttParams`、`NttBuffers` 和 `LaunchNtt` 仍是内部 C++17 接口，不是稳定的公共 C ABI。调用者持有设备缓冲区和 stream；启动接口不主动同步，缓冲区必须保持有效直到 stream 完成。

设备构建的[安装规则](cmake/npu_lib.cmake)将该文件安装到 `<安装前缀>/include/cann_crypto/ntt/ntt_internal.h`。这是安装目录中的路径，仓库源码根目录下的 `include/cann_crypto/` 不包含该内部头文件；仅构建 Host 测试不会安装它。

上述 `run.sh` 会将设备库和头文件安装到其输出的 `[BUILD] directory` 目录下的 `install/`。如需指定安装位置，将下列 `/path/to/ntt-device-build` 替换为该设备构建目录，再从仓库根目录执行：

```bash
cmake --install /path/to/ntt-device-build --prefix "$PWD/build/ntt-install"
ls build/ntt-install/include/cann_crypto/ntt/ntt_internal.h
```

完整验证命令和依赖说明见[测试说明](tests/README.md)。性能验收继续使用 `scripts/kem_entry.sh`、`scripts/dsa_entry.sh`、`scripts/rns_entry.sh`；`scripts/run_npu_server.sh` 保留已有调用兼容性。

## 31-bit FHE 负循环 NTT / INTT 路径

本组件在同一目录与统一设备库 `cann_crypto_ntt_device` 中新增面向全同态加密（CKKS / BFV / BGV）的 31-bit 负循环 NTT / INTT 实现，计算多项式环 `Z_q[X] / (X^N + 1)` 上的批量多通道 RNS 变换，接口定义见 [op_host/ntt_fhe_ops.h](op_host/ntt_fhe_ops.h) 与 [op_host/ntt_fhe_internal.h](op_host/ntt_fhe_internal.h)：

- **参数范围**：规范无符号 `uint32_t` 余数 `[0, q)`，互异奇素数 `q < 2^31` 且 `q == 1 (mod 2N)`，`N = 2^k in [32, 2^20]`，单次最多 `limbs <= 128` 通道；`N = 65536` 走 4×8-bit 平衡有符号 INT8 Cube 4-Step 矩阵分解与 AIC/AIV 双槽 Ring Handoff 融合核（`batch <= 2047`），`N >= 256` 走 Vector 蝶形（`local6` + 深度向量蝶形），`N >= 32` 走 Scalar 回退。
- **适用分工**：PQC（ML-KEM / ML-DSA `N = 256` 大批量）继续走原有 PQC Cube 路径；31-bit 负循环 FHE 场景（特别是 `N = 65536` 与 `q >= 2^28` / `L > 16` / INTT）使用 `ascend_ntt_u32`、`ascend_intt_from_u32` 与 `ascend_matrix_ntt_*`。
- **Ascend 910B3 实测**（CANN 8.3.RC1，设备驻留，15 次中位数）：在 `N = 65536, B = 4, L = 16`（28-bit）上正向 NTT 为 `0.496 ms`、逆向 INTT 为 `0.540 ms`（相对原有 RNS 路径 `2.449 ms` 加速 `4.94x`）；在 `N = 65536, B = 1, L = 40`（31-bit）上正向 `0.387 ms`、逆向 `0.415 ms`。
