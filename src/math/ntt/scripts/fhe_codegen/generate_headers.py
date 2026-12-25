#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Generate Ascend C NTT vector schedule headers for Cube-matrix NTT/INTT.

Default settings match the validated N=65536 Ascend910B3/950 configuration:
  - 8-row NTT epilogue tile (170 KiB peak UB <= 192 KiB budget)
  - Balanced signed INT8 digits + byte-major Cube output layout
  - Dependency-scheduled PIPE_V barriers
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
COMPONENT_ROOT = SCRIPTS_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from codegen.middle import generate as generate_middle  # noqa: E402
from codegen.ntt_tiles import generate as generate_ntt_tiles  # noqa: E402
from codegen.platform import DEFAULT_UB_BYTES, budget_bytes  # noqa: E402

LICENSE_HEADER = """/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
"""


def _write_generated_files(output_dir: Path, files: dict[str, str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in sorted(files.items()):
        if name.endswith(".h") and "CANN Open Software License Agreement" not in content:
            content = LICENSE_HEADER + "\n" + content
        (output_dir / name).write_text(content, encoding="utf-8")


def generate_all(
    output_dir: Path,
    *,
    soc: str = "Ascend910B3",
    ub_bytes: int = DEFAULT_UB_BYTES,
    rows: int = 8,
    signed: bool = True,
    byte_major: bool = True,
    lazy: bool = True,
    hoist: bool = True,
    mode: str = "dependency",
    compact: bool = False,
    prefetch: bool = False,
    fast_paths: bool = True,
) -> dict[str, str]:
    budget = budget_bytes(ub_bytes)
    files: dict[str, str] = {}
    files.update(generate_middle(mode, hoist=hoist and not signed))
    files.update(
        generate_ntt_tiles(
            mode,
            hoist=hoist,
            lazy=lazy,
            rows=rows,
            signed=signed,
            byte_major=byte_major,
            compact=compact,
            prefetch=prefetch,
            budget=budget,
        )
    )
    files["ntt_tile_config.h"] = (
        "#pragma once\n"
        f"namespace turbofhe_npu {{ constexpr unsigned ntt_compiled_rows = {rows}; }}\n"
    )
    files["layered_options.h"] = (
        "#pragma once\n"
        f"#define TURBOFHE_NPU_EXECUTION_FAST_PATHS {int(fast_paths)}\n"
    )
    files["platform_config.h"] = (
        "#pragma once\n"
        f"#define TURBOFHE_NPU_UB_BYTES {budget}\n"
        f"#define TURBOFHE_NPU_SOC_NAME {json.dumps(soc)}\n"
    )
    _write_generated_files(output_dir, files)
    return files


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Generate Ascend C NTT schedule headers")
    parser.add_argument("--output", type=Path, default=COMPONENT_ROOT / "op_kernel" / "fhe" / "generated")
    parser.add_argument("--soc", default="Ascend910B3")
    parser.add_argument("--ub-bytes", type=int, default=DEFAULT_UB_BYTES)
    parser.add_argument("--rows", type=int, choices=(4, 8), default=8)
    parser.add_argument("--unsigned", action="store_true", help="Disable balanced signed digits & byte-major")
    parser.add_argument("--mode", choices=("dependency", "serial"), default="dependency")
    args = parser.parse_args()

    signed = not args.unsigned
    files = generate_all(
        args.output,
        soc=args.soc,
        ub_bytes=args.ub_bytes,
        rows=args.rows,
        signed=signed,
        byte_major=signed,
        mode=args.mode,
    )
    info = json.loads(files["ntt_schedule.json"])
    logging.info(
        "Generated %d files in %s (rows=%d, signed=%s, peak_ub=%d B)",
        len(files),
        args.output,
        args.rows,
        signed,
        info["ub_upper_bound"],
    )


if __name__ == "__main__":
    main()
