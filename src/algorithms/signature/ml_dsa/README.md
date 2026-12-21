# ML-DSA 批处理内核

面向 Ascend 950 的实验性 Ascend C 组件。目标参数集为 44、65、87。
本组件提供设备内核和部分 Host 参数处理，尚未提供完整的端到端 Host API 或 aclnn 接口。
设备端正确性仍须通过已知答案测试（KAT）和独立参考实现的差分测试。

## 变体

| 构建目录 | 用途 | 目标库 |
| --- | --- | --- |
| [`matrix`](op_kernel/matrix/) | 矩阵展开与密钥生成中的矩阵计算 | `libpqc_mldsa_matrix_npu.so` |
| [`secret_sampling`](op_kernel/secret_sampling/) | 密钥生成中的秘密向量采样 | `libpqc_mldsa_noise_cube_npu.so` |
| [`sign`](op_kernel/sign/) | 独立批量签名 | `libpqc_mldsa_independent_npu.so` |
| [`verify`](op_kernel/verify/) | 独立批量验签 | `libpqc_mldsa_independent_npu.so` |

`sign` 和 `verify` 共用[批处理入口](op_kernel/flow/mldsa_independent.cpp)，各自的构建目录选择对应的采样、挑战计算和 NTT 实现。
每个变体独立编译。不同变体可能导出同名入口或库，必须保留各自的输出目录，不能相互覆盖。
共享的分块描述符和向量运算见 [PQC 数学头文件](../../../math/pqc/)，置换实现见 [Keccak](../../../primitives/keccak/op_kernel/pqc/)。

## Host 测试

在仓库根目录运行。需要 CMake 3.16 以上版本和 C++17 编译器，无需 NPU。

```bash
bash build.sh -u --ophost --components=algorithms/signature/ml_dsa
```

检查参数映射、公私钥和签名长度、签名各部分的布局、非法参数集和不一致的分块描述符。这些测试不执行设备内核。

## 编译设备内核

目标环境为 Linux x86_64、CANN Toolkit 9.1.0、`Ascend950PR_9589`。
先加载 Toolkit 环境，再从仓库根目录执行以下命令。
如果安装位置不同，请将第一行替换为实际的环境脚本路径。

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S src/algorithms/signature/ml_dsa -B build/ml_dsa-950 \
  -DCANN_PQC_BUILD_ASCEND950=ON \
  -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/ml_dsa-950 -j2
```

构建目录为 `build/ml_dsa-950/device/<变体>/`。
仅构建一个变体时可使用 `cmake --build build/ml_dsa-950 --target ml_dsa_matrix`。
默认的 Host 构建不会调用设备编译器。请勿将 910B 编译产物用作本组件的验证结果。
