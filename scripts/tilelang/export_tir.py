"""Export an actual TileLang PrimFunc before any LowerTileOp pass.

Run under a source build of the pinned checkout. For the sequential GEMM:
  python scripts/tilelang/export_tir.py --checkout /path/to/tilelang --output gemm.json

The default output contains TVM's serialized PrimFunc. Pass --fixture to store its
normalized structure for offline replay. Both formats include source identity and parameters.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
TVM_PIN = "0215a96cba91eabac903afa4ec1e42c99257e4c3"
GEMM_SHA256 = "25d16f182bbe21d2cd0ea0edd9541b811120cba609c4d2c3aa4e800e8c946a99"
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
    if expected_tvm.decode() != TVM_PIN or git(tvm_root, "rev-parse", "HEAD").strip() != expected_tvm:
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


def export(checkout, source, function, dimensions, bindings, *, fixture=False):
    root, tvm = runtime(checkout)
    path, digest = pinned_source(root, source)
    if dimensions.keys() & bindings.keys():
        raise ValueError("a name is both a dimension and an outer parameter")
    spec = importlib.util.spec_from_file_location("_tilelang_correspondence_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # get_tir constructs the frontend PrimFunc directly; it does not compile device code.
    prim = getattr(module, function).get_tir(**dimensions, **bindings)
    if fixture:
        payload = {"structure": tir_structure(prim, tvm.tirx)}
    else:
        payload = {"tir": json.loads(tvm.ir.save_json(prim))}
    return {"pin": PIN, "tvm": TVM_PIN, "phase": "frontend.get_tir/pre-LowerTileOp", "source": path.relative_to(root).as_posix(),
            "sha256": digest, "function": function,
            "dimensions": dimensions, "bindings": bindings, "excluded": EXCLUSIONS,
            **payload}


GEMM_SLOTS = ('transpose_A', 'transpose_B', 'M', 'N', 'K', 'policy', 'clear_accum', 'mbar', 'C_row', 'C_col')


def tir_structure(prim, tir):
    buffers, axes = {}, {}

    def buffer(b):
        info = [str(b.scope()), [int(x) for x in b.shape]]
        if b.name in buffers and buffers[b.name] != info:
            raise ValueError(f"conflicting declarations for {b.name}")
        buffers[b.name] = info

    def operand(arg):
        if isinstance(arg, (tir.BufferRegion, tir.BufferLoad)):
            return arg.buffer.name
        if isinstance(arg, tir.Call) and arg.op.name == "tl.region":
            return operand(arg.args[0])
        raise ValueError(f"unrecognized tile region operand: {arg}")

    def axis(name, extent):
        if name in axes:
            raise ValueError(f"repeated launch axis {name}")
        axes[name] = int(extent)

    def walk(stmt):
        if isinstance(stmt, tir.SeqStmt):
            return [event for child in stmt.seq for event in walk(child)]
        if isinstance(stmt, tir.SBlockRealize):
            if not isinstance(stmt.predicate, tir.IntImm) or not int(stmt.predicate):
                raise ValueError("predicated blocks outside the structural subset")
            return walk(stmt.block)
        if isinstance(stmt, tir.SBlock):
            if stmt.init is not None or stmt.match_buffers:
                raise ValueError("unsupported block initialization or buffer alias")
            # This pin stores launch dimensions in the root block attribute;
            # unlike scheduling hints, these determine the physical launch.
            if "tl.launch_threads" in stmt.annotations:
                for dim, val in zip("xyz", stmt.annotations["tl.launch_threads"], strict=True):
                    axis("threadIdx." + dim, val)
            for b in stmt.alloc_buffers:
                buffer(b)
            return walk(stmt.body)
        if isinstance(stmt, tir.AttrStmt) and stmt.attr_key == "thread_extent":
            axis(stmt.node.thread_tag, stmt.value)
            return walk(stmt.body)
        if (isinstance(stmt, tir.Bind) and isinstance(stmt.value, tir.Call)
                and str(stmt.value.op.name) == "tl.launch_thread_idx"
                and len(stmt.value.args) == 1 and int(stmt.value.args[0]) in range(3)):
            return []
        if isinstance(stmt, tir.For):
            if stmt.thread_binding is not None:
                axis(stmt.thread_binding.thread_tag, stmt.extent)
                return walk(stmt.body)
            return [["loop", tir.ForKind(stmt.kind).name.lower(), int(stmt.min), int(stmt.extent),
                     walk(stmt.body)]]
        if isinstance(stmt, tir.Evaluate) and isinstance(stmt.value, tir.Call):
            call = stmt.value
            op = str(call.op.name)
            n = {"tl.tileop.fill": 1, "tl.tileop.copy": 2, "tl.tileop.gemm": 3}.get(op)
            if n is None:
                raise ValueError(f"unsupported TIR intrinsic {op}")
            args = [operand(call.args[i]) for i in range(n)]
            if op == "tl.tileop.fill":
                args.append(float(call.args[1].value))
            elif op == "tl.tileop.gemm":
                # The pinned _gemm_dense_slots ABI has exactly three regions and ten scalar slots.
                slots = call.args[3:]
                if len(slots) != len(GEMM_SLOTS) or not all(isinstance(v, tir.IntImm) for v in slots):
                    raise ValueError("unsupported GEMM arguments")
                args.append(dict(zip(GEMM_SLOTS, map(int, slots))))
            return [[op.split(".")[-1], *args]]
        raise ValueError(f"unsupported TIR statement {type(stmt).__name__}: {stmt}")

    for b in prim.buffer_map.values():
        buffer(b)
    events = walk(prim.body)
    return {"buffers": buffers, "launch": axes, "body": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--source", default=GEMM, help="tracked path relative to TileLang")
    parser.add_argument("--function", default="matmul")
    parser.add_argument("--dimensions", type=parameters, default=DIMS)
    parser.add_argument("--bindings", type=parameters, default=BLOCKS)
    parser.add_argument("--fixture", action="store_true", help="write the normalized structure for offline replay")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    artifact = export(args.checkout, args.source, args.function, args.dimensions, args.bindings, fixture=args.fixture)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")


if __name__ == "__main__":
    main()
