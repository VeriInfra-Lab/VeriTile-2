# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check the deterministic fixtures and run Family B1 through veritile-run."""

import ast
import csv
import json
import re
import struct
from pathlib import Path
import subprocess
import sys
import tempfile

from family_specs import family_specs

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments/interp_gpu/specs"
GENERATOR = ROOT / "tests/interp/fixtures/family_b1/generate.py"
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor, read


def check_coverage(specs):
    with (SPECS / "ASSIGNMENT.tsv").open() as f:
        assigned = {row["task"] for row in csv.DictReader(f, delimiter="\t") if row["family"] == "B1"}
    unsupported = (SPECS / "B1/UNSUPPORTED.md").read_text()
    names = re.findall(r"^\| `(\w+)` \| .+ \|$", unsupported, re.MULTILINE)
    if len(names) != len(set(names)):
        raise SystemExit("Family B1 unsupported table contains duplicate tasks")
    runnable = {path.stem for path in specs}
    if overlap := runnable & set(names):
        raise SystemExit(f"Family B1 tasks have both a spec and an unsupported entry: {sorted(overlap)}")
    secondary = {"bmm_chunk_fwd_clear_upper": "bmm_chunk_fwd",
                 "matmul_dequant_int4_unpack": "matmul_dequant_int4",
                 "matmul_dequantize_unpack": "matmul_dequantize",
                 "rms_rbe_matmul_rotary": "rms_rbe_matmul",
                 "matmul_dequantize_s2": "matmul_dequantize"}
    for name, base in secondary.items():
        if name not in runnable or base not in assigned:
            raise SystemExit(f"Family B1 missing secondary {name} or base task {base}")
    accounted = (runnable - secondary.keys()) | set(names)
    missing, extra = assigned - accounted, accounted - assigned
    if missing or extra:
        raise SystemExit(f"Family B1 coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    print(f"Family B1: {len(runnable)} launches, {len(names)} unsupported, {len(assigned)} assigned", flush=True)


def body(task, function):
    source = ROOT / "bench/tritonbench_g" / task / f"{task}.py"
    tree = ast.parse(source.read_text())
    kernel, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == function]
    # Autotune menus are outside the JIT body.
    kernel.decorator_list = []
    return ast.dump(kernel)


def check_exact_copy():
    """An exact-input GEMM can still produce an inexact half, which must be rejected."""
    spec = json.loads((SPECS.parent / "fixture_specs/B1/triton_matmul.json").read_text())
    flags = ["--carrier", spec["launch"]["carrier"], "--grid", ",".join(map(str, spec["grid"]))]
    for key, value in spec["constexpr"].items():
        flags.extend(["--constexpr", f"{key}={value}"])
    for arg in spec["arguments"]:
        if "value" in arg:
            flags.extend(["--scalar", f"{arg['parameter']}={arg['value']}"])
    with tempfile.TemporaryDirectory(prefix="b1-half-") as tmp:
        inputs = []
        # C[0,0] = (1 + 2^-10) * 3 exactly in binary64 and between two FP16 values.
        for name, value in [("a_ptr", 1 + 2**-10), ("b_ptr", 3)]:
            port = spec["input_classes"][0]["inputs"][name]
            tensor = read(ROOT / port["file"])
            path = Path(tmp) / name
            data = struct.pack("<e", value) + bytes(len(tensor.data) - 2)
            path.write_bytes(Tensor("fp16", tensor.shape, data).to_bytes())
            inputs.append(path)
        out = Path(tmp) / "result.tensor"
        proc = subprocess.run([ROOT / ".lake/build/bin/veritile-run", *flags, "triton_matmul", *inputs, out],
                              capture_output=True, text=True)
        if proc.returncode != 1 or "c_ptr[0] is not an FP16 value" not in proc.stderr or out.exists():
            raise SystemExit(f"Family B1 exact FP16 rejection failed: {proc}")


def main():
    if body("matmul_dequant_int4", "matmul4_kernel") != body("matmul_dequantize_int4", "matmul4_kernel"):
        raise SystemExit("Family B1 fused int4 bodies no longer share a mirror")
    if body("matmul_dequant_int4", "dequantize_kernel") != body("matmul_dequantize", "dequantize_kernel"):
        raise SystemExit("Family B1 standalone dequantization bodies no longer share a mirror")
    specs = family_specs("B1")
    if not specs:
        raise SystemExit("Family B1 has no launch specs")
    check_coverage(specs)
    check_exact_copy()
    subprocess.run([sys.executable, GENERATOR, "--check"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, SPECS / "examples/run.py", "--family", "--jobs", "12", *specs],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
