# ML-KEM 批处理内核

面向 Ascend 950 的实验性 Ascend C 组件。目标参数集为 512、768、1024。
本组件提供设备内核和部分 Host 参数处理，尚未提供完整的端到端 Host API 或 aclnn 接口。
设备端正确性仍须通过已知答案测试（KAT）和独立参考实现的差分测试。

## 变体

| 构建目录 | 用途 | 目标库 |
| --- | --- | --- |
| [`core`](op_kernel/core/) | 矩阵生成、封装准备、噪声与封装主核 | `libpqc_mlkem_encnoise_npu.so` |
| [`encaps`](op_kernel/encaps/) | 单独调优的封装主核 | `libpqc_mlkem_tune_npu.so` |
| [`decaps`](op_kernel/decaps/) | 带重加密路径的主核、解密与共享密钥选择 | `libpqc_mlkem_encnoise_npu.so` |

三个变体共用[封装主核](op_kernel/common/mlkem_encaps_main.cpp)。`encaps` 启用调优版 NTT，`decaps` 启用重加密路径。
每个变体独立编译。不同变体可能导出同名入口或库，必须保留各自的输出目录，不能相互覆盖。
共享的分块描述符和向量运算见 [PQC 数学头文件](../../../math/pqc/)，置换实现见 [Keccak](../../../primitives/keccak/op_kernel/pqc/)。

## Host 测试

在仓库根目录运行。需要 CMake 3.16 以上版本和 C++17 编译器，无需 NPU。

```bash
bash build.sh -u --ophost --components=algorithms/kem/ml_kem
```

核对公钥、私钥和密文长度，检查三个操作的输入输出步长、三种噪声布局、越界拒绝、NTT 索引往返和 Keccak 轮常数。这些测试不执行设备内核。

## 编译设备内核

目标环境为 Linux x86_64、CANN Toolkit 9.1.0、`Ascend950PR_9589`。
先加载 Toolkit 环境，再从仓库根目录执行以下命令。
如果安装位置不同，请将第一行替换为实际的环境脚本路径。

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S src/algorithms/kem/ml_kem -B build/ml_kem-950 \
  -DCANN_PQC_BUILD_ASCEND950=ON \
  -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/ml_kem-950 -j2
```

构建目录为 `build/ml_kem-950/device/<变体>/`。
仅构建一个变体时可使用 `cmake --build build/ml_kem-950 --target ml_kem_core`。
默认的 Host 构建不会调用设备编译器。请勿将 910B 编译产物用作本组件的验证结果。
