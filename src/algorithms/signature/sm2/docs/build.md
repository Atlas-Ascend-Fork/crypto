# ABI v3 构建与验证

0.3.2 security-v2 保留 ABI v3 和五个公开入口。2026-12-03 的本地与 910B3 / CANN 9.0.0 原生结果对应 [验证说明](validation.md) 所列的源码树；2026-11-23 的性能结果属于更早的基线，不能作为新版性能结果。

## 安全内存函数依赖

主机代码直接调用社区要求的 `memcpy_s`/`memset_s` 并检查返回值；不内置替代实现，不在配置时下载依赖。需预先安装兼容的 secure-C 库。构建可从 CANN 环境查找 `securec.h` 和 `c_sec`，或传入 `-DCANN_SECUREC_ROOT=/path/to/securec`（含 include 和 lib/lib64）。也可同时显式指定 `CANN_SECUREC_INCLUDE_DIR` 与 `CANN_SECUREC_LIBRARY`。

本地核对使用 OpenHarmony 官方 bounds_checking_function 固定版本 `61baa7a3eb9347efca58397d1d0504faa96d79f0`，源码及二进制不包含在本 PR 中。安装后的动态库仍需要其运行时依赖；纯 C 消费方无需包含 securec 头。启用安装后 NPU 示例时，示例自身也需找到 secure-C（可设 CANN_SECUREC_ROOT）。

设备内核不调用主机 secure-C：仅对内部持有的敏感存储作固定长度 volatile 写零。已完成设备编译和作用域退出后的清零断言；这不证明所有寄存器或编译器副本均被擦除。

## 本地验证命令

在完整源码根目录执行：

```sh
cmake -S src/algorithms/signature/sm2 -B build/sm2-v3-host \
  -DCMAKE_BUILD_TYPE=Release -DCANN_BUILD_DEVICE=OFF -DCANN_BUILD_TESTS=ON \
  -DCRYPTO_SM2_BATCH_OPENSSL_TESTS=ON -DCRYPTO_SM2_OPENSSL_TESTS=ON \
  -DCRYPTO_EC256_OPENSSL_TESTS=ON -DCRYPTO_UINT256_OPENSSL_TESTS=ON
cmake --build build/sm2-v3-host --parallel 3
cmake -E chdir build/sm2-v3-host ctest --parallel 3 --output-on-failure --no-tests=error
cmake --install build/sm2-v3-host --prefix "$PWD/build/sm2-v3-install"
cmake -S src/algorithms/signature/sm2/examples -B build/sm2-v3-consumer -DCMAKE_PREFIX_PATH="$PWD/build/sm2-v3-install"
cmake --build build/sm2-v3-consumer --parallel 2
cmake -E chdir build/sm2-v3-consumer ctest --output-on-failure --no-tests=error
```

完整 Host 配置需要 OpenSSL 3；独立 sign/cipher/core/batch-inverse oracle 可用 ≥1.1.1。本轮实际为 AppleClang 21、OpenSSL 3.6.4。ASan/UBSan 构建使用 `-fsanitize=address,undefined -fno-omit-frame-pointer`，结果见验证说明。生产构建 tests=OFF 不要求 OpenSSL。

## 原生设备复现

```sh
source /path/to/cann/set_env.sh
cmake -S src/algorithms/signature/sm2 -B build/sm2-v3-npu \
  -DCMAKE_BUILD_TYPE=Release -DCANN_BUILD_DEVICE=ON -DCANN_BUILD_TESTS=ON \
  -DCRYPTO_SM2_BATCH_OPENSSL_TESTS=ON \
  -DASCEND_COMPUTE_UNIT=ascend910b -DCMAKE_ASC_RUN_MODE=npu
cmake --build build/sm2-v3-npu --parallel 3
cmake -E chdir build/sm2-v3-npu ctest --parallel 1 --output-on-failure --no-tests=error
cmake --install build/sm2-v3-npu --prefix "$PWD/build/sm2-v3-install-npu"
cmake -S src/algorithms/signature/sm2/examples -B build/sm2-v3-consumer-npu \
  -DCMAKE_PREFIX_PATH="$PWD/build/sm2-v3-install-npu" -DSM2_EXAMPLE_NPU=ON
cmake --build build/sm2-v3-consumer-npu --parallel 2
cmake -E chdir build/sm2-v3-consumer-npu ctest --parallel 1 --output-on-failure --no-tests=error
```

SDK 查找使用仓库的 `cmake/CryptoAscend.cmake`。SM2 的 `Sm2Device.cmake` 配置 910B 目标，Host 使用小端 64 位平台。物理设备可见性按实际容器配置，不能照抄旧物理卡号。原生数学测试注册在同一组件 CTest。另行检查五符号导出、SONAME 3、ASC 注册/调用和安装后真实五入口互操作。性能计时须分列公开 API、应用端到端、CPU 辅助与独立 kernel；历史结果见验证说明。
