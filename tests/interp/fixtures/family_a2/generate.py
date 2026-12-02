"""Generate A2 launch specs and tensor fixtures from independent CPU formulas."""

import argparse
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor


def matrix_reduction():
    width = 4
    # Padding is greater than the true result, so reading it changes the maxima.
    rows = [[-8, -3, -7, -4, 90, 91], [9, -11, 4, 2, 92, 93]]
    row_stride = len(rows[0])
    values = [value for row in rows for value in row]
    maxima = [max(row[:width]) for row in rows]
    source = HERE / "matrix_reduction-input.tensor"
    result = HERE / "matrix_reduction-output.tensor"
    spec = {
        "version": 1,
        "kernel": {
            "name": "matrix_reduction",
            "lean": "VeriTile.Bench.TritonBenchG.MatrixReduction.TypedSource.originalForKernel",
            "source": "bench/tritonbench_g/matrix_reduction/matrix_reduction.py::load_reduce_kernel",
        },
        "grid": [1],
        "launch": {"carrier": "binary64"},
        "constexpr": {"BLOCK_M": len(rows), "BLOCK_N": width},
        "arguments": [
            {"parameter": "x_ptr", "buffer": "x_ptr"},
            {"parameter": "y_ptr", "buffer": "y_ptr"},
            {"parameter": "stride_xm", "value": row_stride},
            {"parameter": "stride_xn", "value": 1},
            {"parameter": "stride_y", "value": 1},
        ],
        "input_classes": [{
            "class": "boundary",
            "inputs": {"x_ptr": {"dtype": "fp32", "shape": [len(rows), row_stride],
                                 "file": source.relative_to(ROOT).as_posix()}},
            "expected": {"y_ptr": result.relative_to(ROOT).as_posix()},
        }],
        "output_buffers": [{"name": "y_ptr", "dtype": "fp32", "shape": [len(rows)]}],
    }
    return {
        source: Tensor("fp32", (len(rows), row_stride),
                       struct.pack(f"<{len(values)}f", *values)).to_bytes(),
        result: Tensor("fp32", (len(rows),),
                       struct.pack(f"<{len(maxima)}f", *maxima)).to_bytes(),
        ROOT / "experiments/interp_gpu/specs/A2/matrix_reduction.json":
            (json.dumps(spec, indent=2) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    for path, expected in matrix_reduction().items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(expected)


if __name__ == "__main__":
    main()
