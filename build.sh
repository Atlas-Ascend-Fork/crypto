#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#
# 仓库构建与测试入口，同时供开发者本地使用和 CI 门禁调用。

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_OUT_PATH="${SCRIPT_DIR}/build"
CANN_SDK_PATH="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-${ASCEND_INSTALL_PATH:-}}}}"

ENABLE_PACKAGE="FALSE"
ENABLE_TEST="FALSE"
UT_LAYERS=""
UT_TIMEOUT="1800"
ALLOW_EMPTY="FALSE"
THREAD_NUM="$(nproc)"
COMPONENTS=""

dotted_line="------------------------------------------------------------"

usage() {
  cat <<'USAGE'
用法: bash build.sh [选项]

构建选项:
    --pkg                  构建全部组件
    --components=a,b       只构建指定组件，逗号分隔，如 --components=primitives/aes
    -j[n]                  编译并发数，默认为 CPU 核数

测试选项:
    -u                     运行单元测试，未指定层时运行全部
    --ophost               仅运行 op_host 层用例，无需昇腾设备。CMake 组件以
                           Host 配置构建后，执行未打 device、kernel_ut 标签的用例
    --opapi                仅运行 op_api 层用例，无需昇腾设备
    --opkernel             运行 CPU Kernel UT，需要 CANN tikicpulib 和 ABI 匹配的
                           GTest，不需要昇腾设备；缺少依赖时报错
    --st                   运行设备系统测试，需要 CANN 环境与昇腾设备
    --ut_timeout=<N>       单用例超时秒数，默认 1800（CPU 仿真耗时较长）
    --allow_empty          未发现可执行测试入口时仅告警；测试失败仍报错

其他:
    -h, --help             显示本帮助

环境变量:
    ASCEND_CANN_PACKAGE_PATH  CANN SDK 路径。未设置时依次读取 ASCEND_HOME_PATH、
                           ASCEND_TOOLKIT_HOME、ASCEND_INSTALL_PATH。
                           有 SDK 时可构建直调库与设备用例，否则仅构建 Host 侧。
                           可选的 torch_extension/ 单独构建 Python wheel，
                           需要配套 CANN、PyTorch 和 torch_npu。
    ASCEND_COMPUTE_UNIT    设备编译目标，默认 ascend910b（Atlas A2），
                           Atlas A3 取 ascend910_93

示例:
    bash build.sh --pkg                 # 编译全部组件
    bash build.sh -u --ophost           # 门禁：只跑 op_host 层，无需设备
    bash build.sh -u --opkernel         # CPU Kernel UT：需要 CANN 与 GTest
    bash build.sh --st                  # 设备 ST：需要昇腾设备
    bash build.sh --pkg -u              # 编译并运行单元测试
    bash build.sh --components=primitives/aes --pkg
USAGE
}

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# 校验整型选项参数（支持 1..2147483647 或 0..2147483647）并归一化前导零
validate_int_range() {
  local opt="$1"
  local val="$2"
  local min_val="$3"
  case "${val}" in
    '' | *[!0-9]*)
      echo "无效整数参数 ${opt}: '${val}'" >&2
      usage >&2
      exit 1
      ;;
  esac
  local stripped="${val}"
  while [ "${#stripped}" -gt 1 ] && [ "${stripped#0}" != "${stripped}" ]; do
    stripped="${stripped#0}"
  done
  local overflow=0
  if [ "${#stripped}" -gt 10 ]; then
    overflow=1
  elif [ "${#stripped}" -eq 10 ]; then
    local head="${stripped%?}"
    local tail="${stripped#${head}}"
    if [ "${head}" -gt 214748364 ] || { [ "${head}" -eq 214748364 ] && [ "${tail}" -gt 7 ]; }; then
      overflow=1
    fi
  fi
  if [ "${overflow}" -ne 0 ] || [ "${stripped}" -lt "${min_val}" ]; then
    echo "参数 ${opt} 超出合法范围（需为 ${min_val}..2147483647 的整数）: '${val}'" >&2
    usage >&2
    exit 1
  fi
  PARSED_INT="${stripped}"
}

# 显式组件选择必须完整有效；先验证全部条目，再开始构建，避免部分编译后误报成功。
validate_components() {
  [ -z "${COMPONENTS}" ] && return 0
  local component
  while IFS= read -r component; do
    if [[ -z "${component}" || "/${component}/" == *"/../"* || "${component}" == /* || "${component}" == *";"* ]] ||
       { [ ! -f "${SCRIPT_DIR}/src/${component}/setup.py" ] && [ ! -f "${SCRIPT_DIR}/src/${component}/CMakeLists.txt" ]; }; then
      echo "无效组件，未找到构建入口: ${component}" >&2
      return 1
    fi
  done < <(printf '%s\n' "${COMPONENTS}" | tr ',' '\n')
}

checkopts() {
  while [ -n "$1" ]; do
    case "$1" in
      --pkg)            ENABLE_PACKAGE="TRUE" ;;
      -u)               ENABLE_TEST="TRUE" ;;
      --ophost)         UT_LAYERS="${UT_LAYERS} op_host" ;;
      --opapi)          UT_LAYERS="${UT_LAYERS} op_api" ;;
      --opkernel)       UT_LAYERS="${UT_LAYERS} op_kernel" ;;
      --st)             ENABLE_TEST="TRUE"; UT_LAYERS="${UT_LAYERS} st" ;;
      --ut_timeout=*)
        validate_int_range "--ut_timeout" "${1#*=}" 0
        UT_TIMEOUT="${PARSED_INT}" ;;
      --ut_timeout)
        if [ $# -lt 2 ]; then
          echo "选项 --ut_timeout 缺少参数" >&2
          usage >&2
          exit 1
        fi
        validate_int_range "--ut_timeout" "$2" 0
        UT_TIMEOUT="${PARSED_INT}"
        shift ;;
      --allow_empty)    ALLOW_EMPTY="TRUE" ;;
      --components=*)
        COMPONENTS="${1#*=}"
        if [ -z "${COMPONENTS}" ]; then
          echo "组件列表不能为空" >&2
          exit 1
        fi ;;
      -j)
        if [ $# -lt 2 ]; then
          echo "选项 -j 缺少线程数参数" >&2
          usage >&2
          exit 1
        fi
        validate_int_range "-j" "$2" 1
        THREAD_NUM="${PARSED_INT}"
        shift ;;
      -j*)
        validate_int_range "-j" "${1#-j}" 1
        THREAD_NUM="${PARSED_INT}" ;;
      -h|--help)        usage; exit 0 ;;
      *)                echo "未知选项: $1"; usage; exit 1 ;;
    esac
    shift
  done
  if [ "${ENABLE_PACKAGE}" == "FALSE" ] && [ "${ENABLE_TEST}" == "FALSE" ]; then
    usage; exit 1
  fi
  validate_components
}

# 列出待处理组件。组件为 src 下自带构建文件、且其祖先目录均无构建文件的目录，
# 因此层级不限：primitives/aes、primitives/keccak、math/ntt 为两级，
# algorithms/hash/shake 为三级，而 tests、examples、cmake 等子目录不会被误判为组件。
list_components() {
  if [ -n "${COMPONENTS}" ]; then
    echo "${COMPONENTS}" | tr ',' '\n'
    return
  fi
  local file dir rel parent is_nested
  while IFS= read -r file; do
    dir="$(dirname "${file}")"
    rel="${dir#"${SCRIPT_DIR}/src/"}"
    is_nested=0
    parent="$(dirname "${dir}")"
    while [ "${parent}" != "${SCRIPT_DIR}/src" ] && [ "${parent}" != "/" ]; do
      if [ -f "${parent}/CMakeLists.txt" ] || [ -f "${parent}/setup.py" ]; then
        is_nested=1
        break
      fi
      parent="$(dirname "${parent}")"
    done
    [ "${is_nested}" -eq 0 ] && echo "${rel}"
  done < <(find "${SCRIPT_DIR}/src" \( -name CMakeLists.txt -o -name setup.py \) -type f 2>/dev/null | sort) | sort -u
}

# CANN kernel 直调组件的构建开关。
# 有 CANN 环境时构建 kernel 直调库，否则只构建 Host 侧，便于本地开发与无卡环境自检。
cann_cmake_args() {
  local build_tests="$1"
  local args=(-DCMAKE_BUILD_TYPE=Release "-DCANN_BUILD_TESTS=${build_tests}" -DCANN_BUILD_CPU_DEBUG_TESTS=OFF)
  if [ -n "${CANN_SDK_PATH}" ]; then
    args+=(-DCANN_BUILD_DEVICE=ON "-DASCEND_COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT:-ascend910b}"
           "-DASCEND_CANN_PACKAGE_PATH=${CANN_SDK_PATH}"
           "-DPython3_EXECUTABLE=$(command -v python3)")
  else
    args+=(-DCANN_BUILD_DEVICE=OFF)
  fi
  printf '%s\n' "${args[@]}"
}

# 组件是否使用 CANN kernel 直调构建，以顶层 CMakeLists.txt 中的 CANN_BUILD_TESTS 开关判定。
is_cann_component() {
  [ -f "$1/CMakeLists.txt" ] && grep -q 'CANN_BUILD_TESTS' "$1/CMakeLists.txt"
}

build_wheel() (
  local name="$1" dir="${SCRIPT_DIR}/src/$1"
  log "构建 ${name}（Python wheel）"
  cd "${dir}"
  [ -f requirements.txt ] && pip install -r requirements.txt
  python3 -m build --wheel --no-isolation
  python3 -m pip install dist/*.whl --force-reinstall --no-deps
)

has_pytest_files() {
  [ -d "$1" ] && [ -n "$(find "$1" -type f \( -name 'test_*.py' -o -name '*_test.py' \) -print -quit)" ]
}

build_package() (
  echo ${dotted_line}; log "开始编译"
  local native=() wheels=() c
  while IFS= read -r c; do
    if [ -f "${SCRIPT_DIR}/src/${c}/setup.py" ]; then
      wheels+=("${c}")
    else
      native+=("${c}")
    fi
  done < <(list_components)

  local built=$(( ${#native[@]} + ${#wheels[@]} ))
  if [ ${#native[@]} -gt 0 ]; then
    local selected profile=host scope=all
    selected=$(IFS=';'; echo "${native[*]}")
    if [ -n "${COMPONENTS}" ]; then
      if [ ${#native[@]} -eq 1 ]; then
        scope="${native[0]}"
      else
        scope=$(printf '%s' "${selected}" | sha256sum | cut -c1-16)
      fi
    fi
    if [ -n "${CANN_SDK_PATH}" ]; then
      profile="device-${ASCEND_COMPUTE_UNIT:-ascend910b}"
      export ASCEND_HOME_PATH="${CANN_SDK_PATH}"
    fi
    local build_dir="${BUILD_OUT_PATH}/pkg-${profile}/${scope}" args=()
    mapfile -t args < <(cann_cmake_args OFF)
    log "构建 ${#native[@]} 个原生组件（${build_dir}）"
    cmake -S "${SCRIPT_DIR}" -B "${build_dir}" "-DCANN_CRYPTO_COMPONENTS=${selected}" \
      -DBUILD_TESTING=OFF "${args[@]}"
    cmake --build "${build_dir}" -j "${THREAD_NUM}"
  fi
  for c in "${wheels[@]}"; do
    build_wheel "${c}"
  done
  [ "${built}" -eq 0 ] && log "未发现可构建组件"
  log "编译完成，共 ${built} 个组件"
)

build_ut() {
  # 探测 pytest-timeout 是否可用，决定是否传 --timeout
  PYTEST_TIMEOUT_ARG=""
  if python3 -c "import pytest_timeout" >/dev/null 2>&1; then
    PYTEST_TIMEOUT_ARG="--timeout=${UT_TIMEOUT}"
  else
    log "未安装 pytest-timeout，pytest 用例不设置超时"
  fi

  local layers="${UT_LAYERS}"
  [ -z "${layers}" ] && layers="common op_api op_host op_kernel"
  echo ${dotted_line}; log "开始测试，层次：${layers}"

  local ran=0 failed=()

  # 只执行一次 pytest。超时参数依赖 pytest-timeout，事先探测其是否可用，
  # 不能靠「失败后去掉参数重跑」，那样会把真实的用例失败掩盖成通过。
  run_pytest() {
    local dir="$1" label="$2"
    has_pytest_files "${dir}" || return 0
    ran=$((ran + 1))
    log "测试 ${label}（pytest）"
    pytest "${dir}" -v ${PYTEST_TIMEOUT_ARG} || failed+=("${label}")
  }

  # 配置并构建组件，随后按标签筛选用例执行。
  # ctest 必须对构建目录执行：对源码目录执行时没有 CTestTestfile.cmake，
  # ctest 会打印 No tests were found 并返回 0，门禁将在零覆盖下亮绿灯。
  run_ctest() {
    local comp="$1" label="$2" build_dir="$3"
    local filter=("$4" "$5"); shift 5
    ran=$((ran + 1))
    log "测试 ${label}（CTest）"
    if ! (
      cmake -S "${SCRIPT_DIR}" -B "${build_dir}" "-DCANN_CRYPTO_COMPONENTS=${comp}" \
        -DBUILD_TESTING=ON -DCANN_BUILD_TESTS=ON "$@" &&
      cmake --build "${build_dir}" -j "${THREAD_NUM}" &&
      cd "${build_dir}" &&
      # CTest 3.16 lacks --test-dir and --no-tests=error.
      if ctest -N "${filter[@]}" | grep -q '^Total Tests: [1-9]'; then
        ctest "${filter[@]}" --output-on-failure --timeout "${UT_TIMEOUT}"
      else
        log "未发现匹配的 CTest 用例：${label}"
        exit 1
      fi
    ); then
      failed+=("${label}")
    fi
  }

  # 仓库级用例：tests/ut/<layer>
  for l in ${layers}; do
    run_pytest "${SCRIPT_DIR}/tests/ut/${l}" "tests/ut/${l}"
  done

  local soc="${ASCEND_COMPUTE_UNIT:-ascend910b}"
  for c in $(list_components); do
    local comp_dir="${SCRIPT_DIR}/src/${c}" base="${SCRIPT_DIR}/src/${c}/tests"

    # op_host 层：不依赖昇腾设备，构建 Host 侧后执行未打 device、kernel_ut 标签的用例。
    # 以 tests/CMakeLists.txt 为准：仅 CTest 组织的测试走此分支，
    # pytest 组件的纯 Host 用例单独放在 tests/ut/op_host。
    if echo "${layers}" | grep -qw op_host && [ -f "${base}/CMakeLists.txt" ] \
        && [ -f "${comp_dir}/CMakeLists.txt" ]; then
      run_ctest "${c}" "${c}/op_host" "${BUILD_OUT_PATH}/host/${c}" \
        -LE "device|kernel_ut" -DCMAKE_BUILD_TYPE=Release -DCANN_BUILD_DEVICE=OFF \
        -DCANN_BUILD_CPU_DEBUG_TESTS=OFF
    elif echo "${layers}" | grep -qw op_host; then
      run_pytest "${base}/ut/op_host" "${c}/op_host"
    fi

    # CPU Kernel UT 与设备 ST 分开，避免 -u 将设备覆盖误报为单元测试。
    if echo "${layers}" | grep -qw op_kernel && [ -f "${base}/ut/op_kernel/CMakeLists.txt" ]; then
      if [ -z "${CANN_SDK_PATH}" ]; then
        log "无法运行 ${c}/op_kernel：请设置 ASCEND_CANN_PACKAGE_PATH，并提供 tikicpulib 与 ABI 匹配的 GTest"
        failed+=("${c}/op_kernel")
      else
        local kernel_args=(-DCMAKE_BUILD_TYPE=Release -DCANN_BUILD_DEVICE=OFF
          -DCANN_BUILD_CPU_DEBUG_TESTS=ON "-DASCEND_CANN_PACKAGE_PATH=${CANN_SDK_PATH}"
          "-DCANN_KERNEL_UT_TIMEOUT=${UT_TIMEOUT}")
        ASCEND_HOME_PATH="${CANN_SDK_PATH}" run_ctest "${c}" "${c}/op_kernel" "${BUILD_OUT_PATH}/kernel-ut/${c}" \
          -L kernel_ut "${kernel_args[@]}"
      fi
    fi

    if echo "${layers}" | grep -qw st; then
      if is_cann_component "${comp_dir}"; then
        if [ -z "${CANN_SDK_PATH}" ]; then
          log "无法运行 ${c}/st：未设置 CANN SDK 路径（ASCEND_CANN_PACKAGE_PATH）"
          failed+=("${c}/st")
        else
          local dev_args=()
          mapfile -t dev_args < <(cann_cmake_args ON)
          ASCEND_HOME_PATH="${CANN_SDK_PATH}" run_ctest "${c}" "${c}/st" "${BUILD_OUT_PATH}/device-${soc}/${c}" \
            -L device "${dev_args[@]}"
        fi
      fi
      # 尚未按层拆分的 Python 组件，其原有完整设备用例暂归入 ST。
      [ -d "${base}/ut" ] || run_pytest "${base}" "${c}"
    fi

    # 其余层次沿用目录约定：src/<组件>/tests/ut/<layer>
    for l in ${layers}; do
      [ "${l}" = "op_host" ] && continue
      [ "${l}" = "op_kernel" ] && continue
      [ "${l}" = "st" ] && continue
      run_pytest "${base}/ut/${l}" "${c}/ut/${l}"
    done
  done

  if [ ${#failed[@]} -gt 0 ]; then
    log "失败: ${failed[*]}"
    return 1
  fi
  if [ "${ran}" -eq 0 ]; then
    if [ -n "${UT_LAYERS}" ]; then
      # 显式指定了层次却一个用例都没发现，说明用例缺失或路径不对。
      # 此处若返回成功，门禁会在零覆盖的情况下亮绿灯。
      if [ "${ALLOW_EMPTY}" == "TRUE" ]; then
        log "警告：指定层次 ${UT_LAYERS} 下未发现任何用例，已指定 --allow_empty，按通过处理"
        return 0
      fi
      log "错误：指定层次 ${UT_LAYERS} 下未发现任何用例"
      return 1
    fi
    log "未发现可执行的用例"
    return 0
  fi
  log "全部通过，共 ${ran} 组"
}

main() {
  checkopts "$@"
  [ "${ENABLE_PACKAGE}" == "TRUE" ] && build_package
  [ "${ENABLE_TEST}" == "TRUE" ] && build_ut
  return 0
}

main "$@"
