"""Run the shared correspondence gate on both T01 files and their reviewed launch ABI."""
import ast
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.check_body_corpus import jit_functions
from scripts.bench.jit_correspondence import check


def check_fixed_geometry(source):
    """Compare the actual fixed Python launch with the elaborated Lean host contract."""
    module = ast.parse(source)
    main, = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    kernel, = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "producer_consumer_kernel"]
    launch, = [n for n in ast.walk(main) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Subscript) and isinstance(n.func.value, ast.Name)
               and n.func.value.id == kernel.name]
    args = dict(zip((arg.arg for arg in kernel.args.args), launch.args, strict=True))
    geometry = {}
    for param, name, declaration in (
        ("num_inputs", "INPUT_SIZE", "inputItems"), ("queue_size", "QUEUE_SIZE", "slots"),
        ("BLOCK_SIZE", "BLOCK_SIZE", "tileWidth"),
    ):
        if not isinstance(args[param], ast.Name) or args[param].id != name:
            raise ValueError(f"fixed launch: expected {param} to use {name}")
        value, = [n.value for n in module.body if isinstance(n, ast.Assign) and
                  any(isinstance(target, ast.Name) and target.id == name for target in n.targets)]
        geometry[declaration] = ast.literal_eval(value)
    geometry["producers"] = ast.literal_eval(args["NUM_PRODUCER_SMS"])
    geometry["consumers"] = ast.literal_eval(args["NUM_CONSUMER_SMS"])
    grid, = ast.literal_eval(launch.func.slice)
    geometry["producers + consumers"] = grid
    if any(type(n) is not int or n <= 0 for n in geometry.values()):
        raise ValueError(f"fixed launch: expected positive integer geometry, got {geometry}")
    checks = [f"#guard {name} == {value}" for name, value in geometry.items()]
    probe = "\n".join(["import bench.dist.tutorials.T01.Contract", "open VeriTile.Bench.T01.Fixed", *checks])
    subprocess.run(["lake", "env", "lean", "--stdin"], input=probe, text=True, cwd=ROOT, check=True)
    print("Fixed host geometry agrees with Contract: " + ", ".join(f"{k}={v}" for k, v in geometry.items()))


def main():
    kernel = "producer_consumer_kernel"
    abi = {
        "pointers": [["input_ptr", "fp32"], ["output_ptr", "fp32"],
                     ["queue_ptr", "fp32"], ["signal_ptr", "i64"]],
        "scalars": [["num_inputs", "integer"]],
        "constexpr": ["rank", "num_ranks", "queue_size", "BLOCK_SIZE",
                      "NUM_PRODUCER_SMS", "NUM_CONSUMER_SMS"],
    }
    lean = (HERE / "Kernels.lean").read_text()
    sources = (
        ("", kernel, "e14944ca567312c74923e3fd5750301c3a6914a034f8c3c37d7c742dd384c913"),
        ("-fixed", kernel + "_fixed", "70bcc8e9831a1334685df455c598722065c9a67539bf5c8b1a69b1fa809875d2"),
    )
    for suffix, definition, expected_digest in sources:
        path = HERE / f"01-distributed-notify-wait{suffix}.py"
        if sha256(path.read_bytes()).hexdigest() != expected_digest:
            raise ValueError(f"{path.name}: source SHA-256 differs from the pinned file")
        if [x["function"] for x in jit_functions(path)] != [kernel]:
            raise ValueError(f"{path.name}: expected one distributed JIT named {kernel}")
        source = path.read_text()
        result = check(source, lean, kernel, definition, "callSignature", abi)
        if (result["status"], result["mode"], result["statements"]) != ("PASS", "pasted_body", 2):
            raise ValueError(f"{path.name}: incomplete correspondence: {result}")
        print(f"{path.name}: PASS ({definition}, complete body and launch ABI)")
        if suffix == "-fixed":
            check_fixed_geometry(source)


if __name__ == "__main__":
    main()
