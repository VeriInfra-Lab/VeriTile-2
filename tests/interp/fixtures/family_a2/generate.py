"""Generate A2 launch specs and tensor fixtures from independent CPU formulas."""

import argparse
import json
import math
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


def softmax_triton(variant):
    task = f"softmax_triton{variant}"
    rows = [[-3, -2, -1], [100, 100, 100]]
    width = len(rows[0])
    shape = [len(rows), width]
    source = HERE / f"{task}-input.tensor"
    result = HERE / f"{task}-output.tensor"
    values = [value for row in rows for value in row]
    expected = []
    for row in rows:
        exponentials = [math.exp(value - max(row)) for value in row]
        total = sum(exponentials)
        expected.extend(value / total for value in exponentials)
    spec = {
        "version": 1,
        "kernel": {
            "name": task,
            "lean": f"VeriTile.Bench.Repairs.SoftmaxTriton{variant}.softmax_kernel",
            "source": f"bench/tritonbench_g/{task}/{task}.py::softmax_kernel",
        },
        "grid": [len(rows)],
        "launch": {"carrier": "binary64"},
        "constexpr": {"BLOCK_SIZE": 4},
        "arguments": [
            {"parameter": "output_ptr", "buffer": "output_ptr"},
            {"parameter": "input_ptr", "buffer": "input_ptr"},
            {"parameter": "input_row_stride", "value": width},
            {"parameter": "input_col_stride", "value": 1},
            {"parameter": "output_row_stride", "value": width},
            {"parameter": "output_col_stride", "value": 1},
            {"parameter": "n_cols", "value": width},
        ],
        "input_classes": [{
            "class": "boundary",
            "inputs": {"input_ptr": {"dtype": "fp32", "shape": shape,
                                     "file": source.relative_to(ROOT).as_posix()}},
            "expected": {"output_ptr": result.relative_to(ROOT).as_posix()},
        }],
        "output_buffers": [{"name": "output_ptr", "dtype": "fp32", "shape": shape}],
    }
    return {
        source: Tensor("fp32", tuple(shape), struct.pack(f"<{len(values)}f", *values)).to_bytes(),
        result: Tensor("fp32", tuple(shape), struct.pack(f"<{len(expected)}f", *expected)).to_bytes(),
        ROOT / f"experiments/interp_gpu/specs/A2/{task}.json":
            (json.dumps(spec, indent=2) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    for path, expected in (matrix_reduction() | softmax_triton(1) | softmax_triton(2)).items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(expected)


if __name__ == "__main__":
    main()
