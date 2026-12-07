# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
from pathlib import Path
import shutil
import subprocess

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def project(tmp_path):
    shutil.copy2(REPOSITORY_ROOT / "build.sh", tmp_path / "build.sh")
    comp = tmp_path / "src/math/valid"
    comp.mkdir(parents=True)
    (comp / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(valid_smoke LANGUAGES CXX)\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    nproc_stub = bin_dir / "nproc"
    nproc_stub.write_text("#!/bin/bash\necho 4\n", encoding="utf-8")
    nproc_stub.chmod(0o755)
    return tmp_path


def _run_build(project, *arguments):
    env = os.environ.copy()
    env.pop("ASCEND_HOME_PATH", None)
    env["PATH"] = f"{project / 'fake_bin'}:{env.get('PATH', '')}"
    bash_bin = shutil.which("bash") or "/bin/bash"
    return subprocess.run(
        [bash_bin, str(project / "build.sh"), *arguments],
        cwd=project,
        env=env,
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--pkg", "-j"],
        ["--pkg", "-j0"],
        ["--pkg", "-j00"],
        ["--pkg", "-j-1"],
        ["--pkg", "-jabc"],
        ["--pkg", "-j2147483648"],
        ["--pkg", "-j", "0"],
        ["--pkg", "-j", "--pkg"],
        ["-u", "--ut_timeout="],
        ["-u", "--ut_timeout=-1"],
        ["-u", "--ut_timeout=abc"],
        ["-u", "--ut_timeout=2147483648"],
        ["-u", "--ut_timeout"],
    ],
)
def test_invalid_integer_options_fail_fast(project, args):
    result = _run_build(project, *args)
    assert result.returncode != 0
    assert not (project / "build_out").exists()
    assert "开始编译" not in result.stdout
    assert "开始测试" not in result.stdout


def test_valid_zero_ut_timeout_and_leading_zero_jobs_accepted(project):
    result = _run_build(
        project, "-u", "--ophost", "-j", "08", "--ut_timeout=0", "--allow_empty", "--components=math/valid"
    )
    assert result.returncode == 0, result.stdout + result.stderr
