"""Export an actual TileLang PrimFunc before any LowerTileOp pass.

Run under a source build of the pinned checkout. For the sequential GEMM:
  python scripts/tilelang/export_tir.py --checkout /path/to/tilelang --output gemm.json

The JSON contains TVM's serialized PrimFunc, source identity and concrete parameters.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
GEMM = "examples/gemm/example_gemm.py"
DIMS = {"M": 128, "N": 96, "K": 64}
BLOCKS = {"block_M": 32, "block_N": 32, "block_K": 16}
EXCLUSIONS = ["random-number semantics", "dtype-only differences", "annotations"]


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def runtime(checkout):
    root = Path(checkout).resolve(strict=True)
    if git(root, "rev-parse", "HEAD").decode().strip() != PIN:
        raise ValueError(f"TileLang source must be at {PIN}")
    tvm_root = root / "3rdparty/tvm"
    expected_tvm = git(root, "rev-parse", "HEAD:3rdparty/tvm").strip()
    if git(tvm_root, "rev-parse", "HEAD").strip() != expected_tvm:
        raise ValueError("TVM checkout differs from the pinned gitlink")
    for repo in (root, tvm_root):
        if git(repo, "diff", "--name-only", "HEAD", "--ignore-submodules=all"):
            raise ValueError(f"modified tracked sources in {repo}")
    sys.path[:0] = [str(root), str(tvm_root / "python")]
    import tilelang
    from tilelang import tvm
    from tilelang.libinfo import find_lib_path

    for path, owner in ((tilelang.__file__, root / "tilelang"), (tvm.__file__, tvm_root),
                        (find_lib_path("tilelang"), root)):
        if not Path(path).resolve().is_relative_to(owner):
            raise ValueError(f"loaded outside pinned checkout: {path}")
    return root, tvm


def parameters(value):
    data = json.loads(value)
    if not isinstance(data, dict) or not all(isinstance(k, str) and k.isidentifier()
            and type(v) is int and v >= 0 for k, v in data.items()):
        raise ValueError("expected an object of identifier-to-natural bindings")
    return data


def pinned_source(root, source):
    path = (root / source).resolve(strict=True)
    relative = path.relative_to(root).as_posix()
    original = git(root, "show", f"{PIN}:{relative}")
    if path.read_bytes() != original:
        raise ValueError("kernel source differs from its pinned blob")
    return path, hashlib.sha256(original).hexdigest()


def export(checkout, source, function, dimensions, bindings):
    root, tvm = runtime(checkout)
    path, digest = pinned_source(root, source)
    if dimensions.keys() & bindings.keys():
        raise ValueError("a name is both a dimension and an outer parameter")
    spec = importlib.util.spec_from_file_location("_tilelang_correspondence_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # get_tir constructs the frontend PrimFunc directly; it does not compile device code.
    prim = getattr(module, function).get_tir(**dimensions, **bindings)
    return {"pin": PIN, "phase": "frontend.get_tir/pre-LowerTileOp", "source": path.relative_to(root).as_posix(),
            "sha256": digest, "function": function,
            "dimensions": dimensions, "bindings": bindings, "excluded": EXCLUSIONS,
            "tir": json.loads(tvm.ir.save_json(prim))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--source", default=GEMM, help="tracked path relative to TileLang")
    parser.add_argument("--function", default="matmul")
    parser.add_argument("--dimensions", type=parameters, default=DIMS)
    parser.add_argument("--bindings", type=parameters, default=BLOCKS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    artifact = export(args.checkout, args.source, args.function, args.dimensions, args.bindings)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")


if __name__ == "__main__":
    main()
