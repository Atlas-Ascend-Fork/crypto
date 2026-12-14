# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the real runner and CTest with independent Host, Kernel UT and ST cases."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def project(tmp_path, clean_sdk_environment):
    shutil.copy2(ROOT / "build.sh", tmp_path / "build.sh")
    # The fixture exercises runner dispatch without an Ascend compiler or device.
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(test_runner NONE)\n"
        "enable_testing()\n"
        "foreach(component IN LISTS CANN_CRYPTO_COMPONENTS)\n"
        "  add_subdirectory(src/${component})\n"
        "endforeach()\n"
    )
    component = tmp_path / "src/math/fixture"
    (component / "tests/ut/op_kernel").mkdir(parents=True)
    (component / "tests/CMakeLists.txt").touch()
    (component / "tests/ut/op_kernel/CMakeLists.txt").touch()
    (component / "CMakeLists.txt").write_text('''
cmake_minimum_required(VERSION 3.16)
project(test_selection NONE)
enable_testing()
option(CANN_BUILD_TESTS "Tests" ON)
option(CANN_BUILD_DEVICE "Device tests" OFF)
option(CANN_BUILD_CPU_DEBUG_TESTS "CPU kernel tests" OFF)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
function(register_case name label)
    add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/case.py" ${name})
    set_tests_properties(${name} PROPERTIES LABELS ${label})
endfunction()
register_case(host host)
if(CANN_BUILD_CPU_DEBUG_TESTS)
    register_case(kernel kernel_ut)
endif()
if(CANN_BUILD_DEVICE)
    register_case(device device)
endif()
''')
    (component / "case.py").write_text('''
import os
from pathlib import Path
import sys
root = Path(__file__).parent
(root / (sys.argv[1] + ".ran")).write_text(os.environ.get("ASCEND_HOME_PATH", ""))
raise SystemExit(1 if (root / "fail").exists() else 0)
''')
    return tmp_path


def run_tests(project, arguments, with_cann=True):
    env = os.environ.copy()
    if with_cann:
        # The fixture tests dispatch only; it neither compiles nor runs CANN code.
        env["ASCEND_HOME_PATH"] = str(project / "sdk")
    return subprocess.run(
        [str(project / "build.sh"), "--components=math/fixture", "-j1", *arguments],
        env=env, text=True, capture_output=True, timeout=60, check=False,
    )


@pytest.mark.parametrize("arguments,expected", [
    (["-u", "--ophost"], {"host"}),
    (["-u", "--opkernel"], {"kernel"}),
    (["--st"], {"device"}),
    (["-u"], {"host", "kernel"}),
])
def test_only_requested_scope_executes(project, arguments, expected):
    result = run_tests(project, arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    assert {p.stem for p in (project / "src/math/fixture").glob("*.ran")} == expected


@pytest.mark.parametrize("python_case", [None, "test_device.py", "device_test.py"])
def test_st_discovers_only_python_files_for_pytest(project, python_case):
    component = project / "src/math/fixture"
    tests = component / "tests"
    shutil.rmtree(tests / "ut")
    (tests / "test_device.cpp").touch()
    if python_case:
        (tests / python_case).write_text(
            "from pathlib import Path\n"
            "def test_python_device():\n"
            "    Path(__file__).with_suffix('.ran').touch()\n"
        )
    result = run_tests(project, ["--st"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert (component / "device.ran").is_file()
    if python_case:
        assert (tests / python_case).with_suffix(".ran").is_file()


@pytest.mark.parametrize("extra_arguments", [[], ["--allow_empty"]])
def test_removed_opgraph_option_is_rejected(project, extra_arguments):
    result = run_tests(project, ["-u", "--opgraph", *extra_arguments])
    assert result.returncode != 0, result.stdout + result.stderr
    assert "未知选项: --opgraph" in result.stdout
    assert not (project / "src/math/fixture/build").exists()


@pytest.mark.parametrize("arguments", [["-u", "--opkernel"], ["--st"]])
def test_missing_sdk_is_failure_even_when_empty_allowed(project, arguments):
    result = run_tests(project, [*arguments, "--allow_empty"], with_cann=False)
    assert result.returncode != 0, result.stdout + result.stderr
    assert not list((project / "src/math/fixture").glob("*.ran"))


@pytest.mark.parametrize("arguments", [["-u", "--ophost"], ["-u", "--opkernel"], ["--st"]])
def test_selected_test_failure_is_propagated(project, arguments):
    (project / "src/math/fixture/fail").touch()
    result = run_tests(project, [*arguments, "--allow_empty"])
    assert result.returncode != 0, result.stdout + result.stderr
    assert list((project / "src/math/fixture").glob("*.ran"))


def test_empty_ctest_selection_fails_even_when_empty_allowed(project):
    source = project / "src/math/fixture/CMakeLists.txt"
    source.write_text(source.read_text().replace("register_case(host host)", ""))
    result = run_tests(project, ["-u", "--ophost", "--allow_empty"])
    assert result.returncode != 0, result.stdout + result.stderr
    assert "未发现匹配的 CTest 用例" in result.stdout


@pytest.mark.parametrize("sdk_roots", [
    ("ASCEND_CANN_PACKAGE_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_INSTALL_PATH"),
    ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_INSTALL_PATH"),
    ("ASCEND_TOOLKIT_HOME", "ASCEND_INSTALL_PATH"),
    ("ASCEND_INSTALL_PATH",),
])
def test_sdk_priority_for_package_kernel_and_device(project, monkeypatch, sdk_roots):
    for name in sdk_roots:
        monkeypatch.setenv(name, str(project / name))
    result = run_tests(project, ["--pkg", "-u", "--ophost", "--opkernel", "--st"], with_cann=False)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = str(project / sdk_roots[0])
    component = project / "src/math/fixture"
    assert (component / "device.ran").read_text() == expected
    assert (component / "kernel.ran").read_text() == expected
    assert (component / "host.ran").read_text() == os.environ.get("ASCEND_HOME_PATH", "")
    caches = [cache for cache in (project / "build").rglob("CMakeCache.txt")
              if "host" not in cache.relative_to(project / "build").parts]
    assert len(caches) == 3
    for cache in caches:
        assert any(line.startswith("ASCEND_CANN_PACKAGE_PATH:") and line.endswith("=" + expected)
                   for line in cache.read_text().splitlines())
