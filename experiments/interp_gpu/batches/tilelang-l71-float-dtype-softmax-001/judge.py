"""Development-side bundle judge for `tilelang-l71-float-dtype-softmax-001` (#2585)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_runner():
    spec = importlib.util.spec_from_file_location("tilelang_l71_float_dtype_softmax_runner", HERE / "runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load_runner()
COMMON = RUNNER.COMMON
CASES = RUNNER.CASES


def judge(raw: Path | str, request_commit: str) -> dict:
    """Judge a raw `tilelang-l71-float-dtype-softmax-001` result bundle."""
    return COMMON.judge_tilelang_bundle(HERE, RUNNER.FAMILY, RUNNER.build_batch(), raw, request_commit)


render_markdown = COMMON.render_tilelang_markdown


def main(argv=None) -> int:
    return COMMON.run_cli_judge(HERE, RUNNER.FAMILY, RUNNER.BATCH_ID, RUNNER.build_batch, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
