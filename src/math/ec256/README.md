# ec256 CPU 椭圆曲线参考实现

状态：已实现 C++17 CPU 短 Weierstrass 曲线点运算，提供独立组件 CMake。
内部接口位于 `ec256_internal.h`，实现位于 `op_host/ec256_cpu.cpp`。
依赖通用 `src/math/uint256/`，生产库不调用 OpenSSL。
这是可变时间的正确性参考实现；暂不具备秘密标量处理所需的常数时间保证。

## 曲线与点表示

曲线为 `y² = x³ + a·x + b (mod p)`；调用方必须提供已知素数 `p > 3`。
`IsValidCurve` 检查 p 为大于 3 的奇数、a/b 在 `[0,p)` 内，以及判别式非零，
不执行素性证明。当前已验证 curveSM2 和两条 p=17 的测试曲线。

- `AffinePoint`：有限点保存 x/y，`infinity=false`；无穷远点为 `x=y=0, infinity=true`。
- `JacobianPoint`：有限点满足 `x_affine=X/Z², y_affine=Y/Z³`；无穷远点统一为 `(1,1,0)`。
- 所有坐标必须在 `[0,p)`，不自动约减输入坐标。其他无穷远点编码会被拒绝。
- 点构造不隐含校验；`IsOnCurve` 及运算入口负责验证。

群运算允许无穷远点，它是单位元。此规则不等于公钥有效性规则；后续 SM2 公钥接口
还需要拒绝无穷远点并落实其验证要求。本组件不提供外部公钥格式解析。

## 已实现接口

| 接口 | 行为 |
| --- | --- |
| `IsValidCurve` | 基本曲线参数检查，不证明素性 |
| `IsOnCurve` | 仿射/Jacobian 坐标范围、编码和曲线方程检查 |
| `ToJacobian` / `ToAffine` | 坐标转换；有限点归一化需一次模逆 |
| `Negate` | 仿射/Jacobian 点取负 |
| `Double` | 仿射/Jacobian 倍点，处理无穷远点及 Y=0 |
| `Add` | 仿射/Jacobian 点加，处理同一点、相反点及无穷远点 |
| `ScalarMultiply` | 完整无符号 256 位标量乘，返回对应类型的点 |

每个运算入口检查曲线与所有点输入，包括标量为零时的点输入。
成功输出为合法点；异常返回 `InvalidCurve`、`InvalidPoint` 或 `ArithmeticError`，
输出保持原值。同类型的输出可以与输入共用同一对象，运算不分配动态内存。

标量不自动按群阶约减，因此可直接验证 `[n]G` 等群阶边界。
标量乘采用从高位到低位的倍点与按位点加；内部循环使用 Jacobian 坐标，
仿射输出最后统一归一化。分支取决于标量位与点值，这一版本仅适用于公开值运算
及参考验证，不能直接承担私钥签名或秘密标量计算。

## 数学依据与分层

通用倍点与点加由短 Weierstrass 群法则独立编写，
公式和坐标含义可与 [EFD Jacobian 页面](https://www.hyperelliptic.org/EFD/g1p/auto-shortw-jacobian.html)
核对。点加显式处理公式在同一点和相反点处的特殊情况。
代码没有引入第三方实现片段。

数学库只接收中性曲线和点类型。curveSM2 的 a、b、Gx、Gy 字定义集中在本目录的
`sm2_curve_words.h`，p、n 集中在 `../uint256/sm2_modulus_words.h`。
算法层参数引用这些常量，`sm2_curve.h` 将它们组合为曲线和基点；数学层不反向引用算法服务。

## 共享设备路径

`op_kernel/vector/sm2_points.h` 和 `op_kernel/public_window.h` 承载既有公开标量验签运算。
秘密标量使用 `op_kernel/sm2_secret_point.h`：固定 256 轮倍点、点加及掩码选择，
显式处理同点、相反点和无穷远点，不使用秘密索引预计算表。
该路径的秘密标量、仿射点及 Montgomery Jacobian 点采用独立内部类型，持有的 limb 在析构时写零，
通过 Lift/Affine 等明确边界转换，复用原始 8×32 位加减乘运算，不能与普通表示直接混用。
批量签名、加密与解密共享此实现；源码固定流程尚非侧信道安全证明。

## 构建与验证

无 OpenSSL 的独立 Release 构建，从仓库根目录执行：

```bash
cmake -S src/math/ec256 -B build/ec256-default \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/ec256-default --parallel 4
ctest --test-dir build/ec256-default --output-on-failure --no-tests=error
```

独立构建自动包含 uint256 依赖与其基础测试。

显式开启 OpenSSL EC 差分（默认关闭；启用后要求 OpenSSL 1.1.1 或更新版本）：

```bash
cmake -S src/math/ec256 -B build/ec256-cpu \
  -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON \
  -DCRYPTO_EC256_OPENSSL_TESTS=ON
cmake --build build/ec256-cpu --parallel 4
ctest --test-dir build/ec256-cpu --output-on-failure --no-tests=error
```

macOS Homebrew 可额外指定 `-DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3`。
OpenSSL 只链接到差分测试，生产库仅使用 ec256/uint256 及标准库。

验证内容：

- 使用 Python 大整数仿射群法则独立计算的 2G、3G 固定答案。
- 无穷远点、相反点、同一点相加、群阶附近的标量、输入/输出共用对象。
- 非单位 Z 的坐标转换、点加、倍点、取负与标量乘。
- 非法坐标、离曲线点、错误无穷远点编码、错误曲线参数及错误保持输出。
- p=17 的两条曲线枚举全部有限点并加入无穷远点，点加穷举对照独立机器整数仿射计算；
  同时核对倍点和标量 0–7，覆盖 Y=0 倍点分支。
- 与 OpenSSL 的曲线参数、基点、加法、倍点、取负和固定/变基点标量乘对照。
- 标量包含 0/1/2/3、n−1/n/n+1、p、256 位最大值和 limb 边界单比特值；
  另用固定种子 `0x534d3203` 生成 12 组随机点对和完整 256 位标量。

新增 `op_kernel/ec256_device_internal.h` 设备标量基线，供 SM2 验签调用；
其构建、设备限制及分层测试见 [NPU 验证说明](../../algorithms/signature/sm2/tests/npu/README.md)。
SM2、ZA、消息接口由上层 SM2 组件提供；稳定公共 ABI 尚未实现。
CPU 正确性结果不代表设备实现已经验证。
