"""Protocol 1 GPU compare batch generator and TileLang harness for `tilelang-l71-float-dtype-softmax-001` (#2585)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILY = "float_dtype_softmax"
BATCH_ID = "tilelang-l71-float-dtype-softmax-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"


def _load_common():
    path = HERE.parent / "tilelang-examples-l71-triton-001" / "tilelang_common.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_l71_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMMON = _load_common()
CASES = COMMON.CASES
COMPILE_ERROR_TAG = COMMON.COMPILE_ERROR_TAG
TileLangCompileError = COMMON.TileLangCompileError
expected_launch = COMMON.expected_launch


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-l71-float-dtype-softmax-001`."""
    return COMMON.build_family_batch(FAMILY, BATCH_ID, ENTRY_PREFIX)


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-l71-float-dtype-softmax-001`."""
    spec = COMMON.validate_family_launch(FAMILY, launch)
    COMMON.execute_tilelang_case(spec, inputs, outputs)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-l71-float-dtype-softmax-001`."""
    spec = COMMON.validate_family_launch(FAMILY, launch)
    CASES.torch_reference(inputs, outputs, spec)


def main(argv=None) -> int:
    return COMMON.run_cli_runner(HERE, FAMILY, BATCH_ID, ENTRY_PREFIX, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
